# Improving Chadian Arabic–French Machine Translation through Vocabulary Expansion and Cross-Lingual Embedding Initialization

**Project Status: Work in Progress**

## 1. Overview

This project investigates approaches to improve automatic machine translation from **Chadian Arabic to French**, with a particular focus on low-resource language modeling and vocabulary expansion in pretrained multilingual language models.

Chadian Arabic is a widely spoken language with limited digital resources and insufficient representation in existing natural language processing (NLP) systems. Developing effective machine translation systems for this language remains challenging due to the scarcity of available linguistic resources and parallel data.

The project initially explored and compared several multilingual and multilingual-adapted sequence-to-sequence models, including **ByT5, AfriByT5, and NLLB-200**.

Through these initial experiments, NLLB demonstrated substantially better translation performance than the other evaluated models in our experimental setting. This observation motivated a second research direction: investigating methods to further improve NLLB's ability to process Chadian Arabic by extending its vocabulary with new tokens and exploring different strategies for initializing their embeddings.

The central idea is to leverage cross-lingual representations to provide more informed initial embeddings for newly introduced Chadian Arabic tokens, rather than relying exclusively on random initialization.

## 2. Research Motivation

Low-resource languages often face significant challenges when using pretrained multilingual language models.

One important limitation is vocabulary coverage. A language may be poorly represented in the tokenizer vocabulary of a pretrained model, resulting in inadequate tokenization and potentially limiting the model's ability to represent its linguistic structures.

For Chadian Arabic, this challenge motivates the exploration of vocabulary expansion and improved initialization strategies.

When new tokens are introduced into a pretrained model, their corresponding embeddings must also be initialized. Random initialization provides a baseline, but it does not explicitly exploit semantic information available in existing multilingual embedding spaces.

This project therefore investigates whether cross-lingual embedding alignment can provide more meaningful representations for newly added Chadian Arabic tokens and potentially improve downstream translation performance.

## 3. Research Objectives

The main objective is to improve Chadian Arabic–French machine translation by investigating vocabulary expansion and embedding initialization strategies for pretrained multilingual models.

The specific objectives are:

- Compare the translation performance of ByT5, AfriByT5, and NLLB on Chadian Arabic–French translation.
- Investigate the limitations of NLLB when processing Chadian Arabic.
- Extend the NLLB tokenizer with new Chadian Arabic tokens.
- Explore different strategies for initializing the embeddings of newly introduced tokens.
- Investigate cross-lingual embedding alignment between Chadian Arabic and French representations.
- Evaluate whether informed embedding initialization can improve NLLB's translation performance.

### Main Research Question

**Can cross-lingual embedding alignment and vocabulary expansion improve the representation and translation of a low-resource language in a pretrained multilingual language model?**

## 4. Initial Model Experiments

The project began with experiments involving three sequence-to-sequence models:

### ByT5

ByT5 is a multilingual text-to-text Transformer model based on byte-level tokenization.

It was investigated as an alternative for processing Chadian Arabic without relying on a conventional subword vocabulary.

### AfriByT5

AfriByT5 is an African-language-oriented adaptation of ByT5, designed to support African languages.

It was included to investigate the potential benefits of using a model specifically developed with African language representation in mind.

### NLLB-200

NLLB (No Language Left Behind) is a multilingual machine translation model developed by Meta AI.

The model was evaluated for Chadian Arabic–French translation and demonstrated substantially better performance than ByT5 and AfriByT5 in the initial experiments.

This result motivated the decision to focus subsequent experiments on improving NLLB rather than continuing to treat all three models as equally central to the project.

**Pretrained model:** `facebook/nllb-200-distilled-600M`

## 5. Improving NLLB through Vocabulary Expansion

Following the initial model comparison, the research shifted toward improving NLLB through the introduction of new Chadian Arabic tokens.

The objective is to investigate whether increasing the tokenizer's vocabulary coverage and providing better initial representations for new tokens can improve the model's ability to process Chadian Arabic.

The experiments explore several initialization strategies.

### 5.1. Random Initialization

The first strategy consists of extending the original NLLB tokenizer with new Chadian Arabic tokens and resizing the model's embedding matrix.

The embeddings corresponding to the newly introduced tokens are initialized randomly.

This approach serves as a baseline against which the other initialization strategies can be compared.

### 5.2. Unsupervised Cross-Lingual Initialization with MUSE

The second strategy explores unsupervised cross-lingual embedding alignment using [MUSE](https://github.com/facebookresearch/MUSE).

The objective is to learn a mapping between:

- Chadian Arabic FastText embeddings.
- French lexical representations extracted from NLLB.

The French representations are constructed by averaging the NLLB input embeddings of the subword tokens corresponding to each French word.

The resulting cross-lingual mapping is used to project Chadian Arabic representations into the French NLLB embedding space.

The alignment experiments involve:

- Adversarial training.
- Synthetic bilingual dictionary induction.
- Cross-domain Similarity Local Scaling (CSLS).
- Orthogonal Procrustes refinement.
- Nearest-neighbor retrieval.
- Mutual nearest-neighbor filtering.

The mapped Chadian Arabic representations are then explored as candidate initializations for newly added NLLB tokens.

### 5.3. Supervised Cross-Lingual Initialization with MUSE

A supervised MUSE-based approach is also investigated.

Unlike the unsupervised approach, supervised alignment uses bilingual seed correspondences to learn the mapping between the Chadian Arabic and French embedding spaces.

The objective is to investigate whether bilingual supervision can produce more reliable cross-lingual correspondences and potentially better initial representations for newly added tokens.

### 5.4. Future Direction: Non-Linear Embedding Initialization

Another research direction is to investigate non-linear mapping methods as an alternative to the linear mapping approaches used in the current MUSE experiments.

This direction remains to be explored and will be considered as the project progresses.

## 6. General Experimental Pipeline

The current research pipeline is organized into the following stages:

**Stage 1 — Initial Model Comparison**

Train and evaluate ByT5, AfriByT5, and NLLB on Chadian Arabic–French translation.

**Stage 2 — NLLB Vocabulary Analysis and Expansion**

Investigate the tokenizer's coverage of Chadian Arabic and introduce additional tokens into the vocabulary.

**Stage 3 — Embedding Preparation**

Prepare Chadian Arabic FastText embeddings and extract French lexical representations from the NLLB embedding matrix.

**Stage 4 — Cross-Lingual Alignment**

Apply supervised and unsupervised MUSE approaches to align the Chadian Arabic and French embedding spaces.

**Stage 5 — Correspondence Selection**

Use nearest-neighbor retrieval, CSLS, and mutual nearest-neighbor filtering to identify candidate cross-lingual correspondences.

**Stage 6 — Custom Embedding Initialization**

Use the resulting representations to initialize the embeddings of newly added Chadian Arabic tokens.

**Stage 7 — Model Training and Evaluation**

Fine-tune and evaluate the extended NLLB model to investigate the impact of the different initialization strategies on translation performance.

## 7. Experimental Comparison

The project aims to compare different approaches to vocabulary expansion and embedding initialization.

| Experiment | Initialization strategy | Status |
|---|---|---|
| Original NLLB | Original pretrained vocabulary | Initial model evaluated |
| NLLB + new tokens | Random initialization | Explored |
| NLLB + MUSE | Unsupervised cross-lingual initialization | Explored |
| NLLB + MUSE | Supervised cross-lingual initialization | Explored |
| NLLB + non-linear mapping | Non-linear initialization | Future experiment |

The purpose of this comparison is to determine whether cross-lingual initialization provides an advantage over random initialization and whether supervised and unsupervised alignment lead to different results.

## 8. Evaluation

The project considers two complementary evaluation perspectives.

### 8.1. Embedding-Level Evaluation

The alignment and initialization strategies can be investigated through:

- Precision at K (P@1, P@5, P@10).
- Mean Reciprocal Rank (MRR).
- Cosine similarity of bilingual correspondences.
- Mutual nearest-neighbor consistency.
- Orthogonality error of the learned mapping.
- Analysis of embedding norms and geometric properties.

### 8.2. Machine Translation Evaluation

The ultimate objective is to determine whether the proposed initialization strategies improve Chadian Arabic–French translation.

Potential evaluation metrics include:

- BLEU.
- chrF.
- COMET.

The different NLLB configurations will be compared to investigate the contribution of vocabulary expansion and embedding initialization.

## 9. Models and Technologies

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning framework | PyTorch |
| Initial translation models | ByT5, AfriByT5, NLLB |
| Main pretrained model | NLLB-200-distilled-600M |
| Word embeddings | FastText |
| Cross-lingual alignment | MUSE |
| Tokenization | SentencePiece |
| NLP framework | Hugging Face Transformers |
| Numerical computation | NumPy |
| Experimental environment | Google Colab |

### Main Model Specifications

| Property | Value |
|---|---|
| Source language | Chadian Arabic |
| Target language | French |
| Main pretrained model | `facebook/nllb-200-distilled-600M` |
| Embedding dimension | 1024 |
| Source embedding space | Chadian Arabic FastText |
| Target embedding space | French NLLB lexical representations |
| Alignment approaches | Supervised and unsupervised MUSE |
| Vocabulary extension | New Chadian Arabic tokens |

## 10. Repository Structure

The repository is organized into four main directories: `Data/`, `models/`, `Notebooks/`, and `curves/`.

```text
Chadian_arabic-update/
│
├── Data/
│   ├── full_dataset/
│   │   ├── arabe_tchad3.txt
│   │   ├── arabic_not_bible.txt
│   │   ├── french_not_bible.txt
│   │   ├── full_data.txt
│   │   └── V_francais_3.txt
│   │
│   ├── synthetics_dataset/
│   │   ├── frenchnews7_reconstituted.csv
│   │   ├── load_it.ipynb
│   │   └── molingal_data_french.txt
│   │
│   ├── train_test_split/
│   │   └── dataset_dict.json
│   │
│   ├── arabic_embedding.vec
│   ├── arabic_embedding_supervised.vec
│   ├── arabic_mutual_nn.vec
│   ├── arabic_subwords.txt
│   ├── french_embedding_supervised.vec
│   ├── french_nllb_espace.vec
│   ├── french_nllb_espace_supervised.vec
│   ├── dico_build_supervised.txt
│   ├── dico_eval_supervised.txt
│   ├── dico_eval.txt
│   ├── vectors-fr.txt
│   ├── vectors-fr_supervised.txt
│   ├── vectors-shu.txt
│   ├── vectors-shu_supervised.txt
│   ├── vocabulaire_unique_french.txt
│   ├── vocabulaire_unique_french_supervised.txt
│   ├── frequence_mots.csv
│   ├── frequence_mots_french.csv
│   └── shu_Latn_sp.vocab
│
├── models/
│   ├── __init__.py
│   ├── embeddings.py
│   ├── trainings.py
│   └── visualisations.py
│
├── Notebooks/
│   ├── preprocessing.ipynb
│   ├── expanding_tokens.ipynb
│   ├── custom_initialisation.ipynb
│   ├── training.ipynb
│   └── backtraslation.ipynb
│
├── curves/
│   ├── afri_loss.png
│   ├── byt5_loss.png
│   ├── nllb_loss.png
│   ├── nllb_muse.png
│   └── nllb_muse_aligned.png
│
├── .gitignore
├── .gitattributes
├── LICENSE
└── README.md
```

### Directory Description

- **`Data/`**: Contains the datasets, embeddings, vocabularies, bilingual dictionaries, and other resources used throughout the experiments.
- **`Data/full_dataset/`**: Contains the main Chadian Arabic and French dataset resources.
- **`Data/synthetics_dataset/`**: Contains resources used in synthetic data experiments.
- **`Data/train_test_split/`**: Stores information related to dataset partitioning.
- **`models/`**: Contains Python modules for embedding processing, training procedures, and visualizations.
- **`Notebooks/`**: Contains the Jupyter notebooks used for preprocessing, vocabulary expansion, custom initialization, model training, and back-translation experiments.
- **`curves/`**: Contains training loss curves and visualizations generated during the experiments.

The repository structure may evolve as the project progresses.

## 11. Project Status

**This project is currently a work in progress.**

The initial experiments comparing ByT5, AfriByT5, and NLLB have been conducted, and subsequent experiments have focused on extending NLLB's vocabulary and investigating different embedding initialization strategies.

However, the research is not yet complete. Further experiments, systematic comparisons, and downstream evaluations are still required.

The repository and this README will be progressively updated as the implementation and experiments evolve.

## 12. Reproducibility

**The project is not yet fully reproducible.**

Since the experimental pipeline is still under development, the complete reproduction instructions are not currently available.

Once the project is finalized, this section will be updated with detailed instructions covering:

- Environment setup and dependency installation.
- Dataset acquisition and preparation.
- Data preprocessing.
- Model and tokenizer loading.
- Initial training and evaluation of ByT5, AfriByT5, and NLLB.
- Extraction and preparation of embedding spaces.
- Supervised and unsupervised MUSE alignment.
- Vocabulary expansion and custom embedding initialization.
- Model fine-tuning and evaluation.
- Commands, configurations, and parameters required to reproduce the experiments.

The objective is to provide a complete and transparent experimental workflow so that other researchers can reproduce the results and build upon this work.

## 13. Acknowledgements

- [Meta AI](https://github.com/facebookresearch/fairseq/tree/main/examples/nllb) for NLLB and multilingual machine translation research.
- [MUSE](https://github.com/facebookresearch/MUSE) for cross-lingual word embedding alignment.
- [Hugging Face](https://huggingface.co/) for pretrained models and NLP tools.
- The FastText team for efficient word representation learning.
- The research communities working on African languages and low-resource NLP.

## 14. Final Note

This repository documents an ongoing research project on low-resource machine translation, multilingual representation learning, and vocabulary expansion.

The implementation, experiments, and evaluation are still in progress. The README will be updated as new methods are investigated and results become available.

**Once the project is completed, the full methodology and step-by-step reproducibility instructions will be provided to enable researchers and practitioners to reproduce the experiments and extend the work to other low-resource languages.
