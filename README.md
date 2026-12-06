# Projet : Paraphrase et Simplification de Phrases en Français

> **Auteur :** FARES MOHAMMED  
> **Dataset :** `CATIE-AQ/frenchPARAPHRASE` — 251 753 paires de phrases françaises  
> **Framework :** HuggingFace Transformers, Streamlit

---

## 📁 Structure du Projet

```
NLP-Miniprojet/
│
├── 📓 kaggle_paraphrase_finetuning.ipynb   ← Notebook Kaggle (pipeline complet)
├── 📓 finetuning_paraphrase.ipynb           ← Notebook fine-tuning (version locale)
├── 📓 preprocessing_frenchparaphrase.ipynb  ← Notebook prétraitement
├── 📓 eda_frenchparaphrase.ipynb            ← Notebook analyse exploratoire
│
├── 🌐 app.py                                ← Interface Streamlit
├── 📋 requirements.txt                      ← Dépendances Python
│
├── outputs/                                 ← Sorties EDA
├── preprocessing_outputs/                   ← Sorties prétraitement
└── models/                                  ← Modèles fine-tunés (générés au run)
```

---

## 🚀 Pipeline Complet (6 Étapes)

| Étape | Description | Livrable |
|-------|-------------|----------|
| **1. Dataset** | Chargement de `CATIE-AQ/frenchPARAPHRASE` (251 753 paires) | Dataset brut |
| **2. Prétraitement** | Normalisation Unicode, déduplication, filtrage longueur | Script nettoyage |
| **3. Embeddings** | `paraphrase-multilingual-MiniLM-L12-v2` — analyse sémantique | Code embeddings |
| **4. Modélisation** | Fine-tuning mT5-small + BARThez (Seq2Seq) | Modèles entraînés |
| **5. Évaluation** | BLEU, ROUGE-1/2/L, Similarité Cosinus | Rapport comparatif |
| **6. Application** | Outil multi-propositions (Diverse Beam + Nucleus Sampling) | Interface Streamlit |

---

## ⚡ Lancer sur Kaggle

1. Uploadez `kaggle_paraphrase_finetuning.ipynb` sur [kaggle.com/code](https://kaggle.com/code)
2. **Activez l'accélérateur GPU** : Settings → Accelerator → GPU T4 x2 (ou P100)
3. Activez l'accès internet : Settings → Internet → On
4. Run All → le modèle sera sauvegardé dans `/kaggle/working/models/`

---

## 🖥️ Lancer l'Interface Streamlit (localement)

### Prérequis
```bash
pip install -r requirements.txt
```

### Lancement
```bash
streamlit run app.py
```

L'application s'ouvre sur `http://localhost:8501`

> **Note :** Pour utiliser un modèle fine-tuné, copiez-le depuis Kaggle dans `./models/mt5_paraphrase_french/`.  
> Sans modèle local, l'app propose de charger `google/mt5-small` depuis HuggingFace (mode zero-shot).

---

## 🤖 Modèles Utilisés

| Modèle | ID HuggingFace | Paramètres | Langue | Rôle |
|--------|---------------|------------|--------|------|
| **mT5-small** | `google/mt5-small` | ~300M | Multilingue (101 langues) | Principal |
| **BARThez** | `moussaKam/barthez` | ~140M | Français | Comparaison |
| **MiniLM-L12** | `paraphrase-multilingual-MiniLM-L12-v2` | ~118M | Multilingue | Embeddings sémantiques |

---

## 📊 Métriques d'Évaluation

### Similarité Lexicale
- **BLEU** : n-gram overlap entre prédiction et référence
- **ROUGE-1, ROUGE-2, ROUGE-L** : recouvrement unigrammes, bigrammes, LCS

### Similarité Sémantique
- **Cosine Similarity (Embeddings)** : via `SentenceTransformer`
  - Mesure si le sens est préservé dans la paraphrase

### Nouveauté Lexicale
- **Taux de copie** : % de prédictions identiques à la source (doit être faible)

---

## 🎯 Résultats Attendus

| Modèle | BLEU | ROUGE-L | Cosine Sém. | Taux Copie |
|--------|------|---------|-------------|------------|
| Baseline (Copie) | ~100 | ~100 | ~1.00 | 100% |
| mT5-small (zero-shot) | ~5-15 | ~20-35 | ~0.70-0.80 | <5% |
| **mT5-small (fine-tuné)** | **~25-40** | **~40-55** | **~0.85-0.92** | **<2%** |
| BARThez (fine-tuné) | ~25-40 | ~40-55 | ~0.85-0.92 | <2% |

---

## 💡 Utilisation Programmatique

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Charger le modèle fine-tuné
model_path = "./models/mt5_paraphrase_french"  # ou /kaggle/working/models/mt5_paraphrase_french
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

# Générer des paraphrases
input_text = "paraphrase: " + "Le gouvernement a présenté son nouveau budget annuel."
inputs = tokenizer(input_text, return_tensors="pt", max_length=128, truncation=True)

# Diverse Beam Search — 3 propositions
outputs = model.generate(
    **inputs,
    max_length=128,
    num_beams=6,
    num_beam_groups=3,
    num_return_sequences=3,
    diversity_penalty=1.2,
    no_repeat_ngram_size=3,
    early_stopping=True,
)

for out in outputs:
    print(tokenizer.decode(out, skip_special_tokens=True))
```

---

## 📚 Références

- **Dataset** : [CATIE-AQ/frenchPARAPHRASE](https://huggingface.co/datasets/CATIE-AQ/frenchPARAPHRASE)
- **mT5** : Xue et al. (2021) — *mT5: A Massively Multilingual Pre-Trained Text-to-Text Transformer*
- **BARThez** : Kamal Eddine et al. (2021) — *BARThez: a Skilled Pretrained French Sequence-to-Sequence Model*
- **Sentence-BERT** : Reimers & Gurevych (2019) — *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*
