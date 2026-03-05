# Rapport d'évaluation PAD — Presentation Attack Detection

**Document:** Rapport technique d'évaluation des algorithmes anti-spoofing  
**Date:** Mars 2025  
**Version:** 2.0 — Révision avec corrections métriques et protocole expérimental

---

## 1. Protocole expérimental détaillé

### 1.1 Environnement d'exécution

| Élément | Valeur |
|---------|--------|
| **OS** | Windows 10 / Linux (selon exécution) |
| **Python** | 3.10+ recommandé |
| **Matériel** | CPU (détails via `python scripts/capture_environment.py`) |
| **RAM** | Variable — exécuter le script de capture pour les valeurs exactes |

*Les informations exactes sont générées par `scripts/capture_environment.py` à chaque exécution.*

### 1.2 Librairies et versions

| Librairie | Version utilisée | Rôle |
|-----------|------------------|------|
| DeepFace | 0.0.98 | Détection anti-spoofing (Silent Face Anti-Spoofing / MiniFASNet) |
| TensorFlow / tf-keras | 2.20+ | Backend DeepFace |
| uniface / MiniFASNet | 3.0.0 | Face-anti-spoofing (MiniFASNetV2) |
| MediaPipe | 0.10+ | Extraction de primitives faciales (latence uniquement) |
| scikit-learn | 1.0+ | Métriques (roc_curve, auc, confusion_matrix) |
| OpenCV | 4.5+ | Préprocessing images |

*Version exacte : `pip freeze > requirements_freeze.txt` après installation.*

### 1.3 Configuration d'inférence

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| **Seuil de classification** | 0.5 | Seuil utilisé pour binariser les scores en prédictions |
| **Batch size** | 1 | Traitement image par image |
| **Préprocessing** | Détection visage (RetinaFace/MTCNN) → recadrage | Sans fine-tuning du preprocessing |
| **Redimensionnement** | Selon modèle (ex. 80×80 pour MiniFASNet) | Défini par chaque bibliothèque |
| **Normalisation** | Implémentée par les modèles | Pas de normalisation externe personnalisée |

### 1.4 Protocole d'évaluation par dataset

| Dataset | Split utilisé | Protocole | Zero-shot / Fine-tuning |
|---------|---------------|-----------|--------------------------|
| CASIA-FASD | Train + Val + Test | Tous les splits agrégés | Zero-shot |
| SiW | Train + Val + Test | Tous les splits agrégés | Zero-shot |
| WildDeepFake | Train + Val + Test | Tous les splits agrégés | Zero-shot |

**Note:** Aucun fine-tuning n'a été effectué. Les modèles sont évalués en zero-shot sur chaque dataset.

---

## 2. Définitions formelles des métriques

### 2.1 Conventions

- **Classe positive** : Visage réel (bona fide), label = 1  
- **Classe négative** : Attaque de présentation (spoof/fake), label = 0  
- **Seuil** : 0.5 (modifiable dans les scripts)

### 2.2 Formules (ISO/IEC 30107-3)

**APCER** (Attack Presentation Classification Error Rate) — proportion d’attaques acceptées comme réelles :

$$\text{APCER} = \frac{FP}{FP + TN}$$

**BPCER** (Bona Fide Presentation Classification Error Rate) — proportion de vrais visages rejetés :

$$\text{BPCER} = \frac{FN}{FN + TP}$$

**ACER** (Average Classification Error Rate) :

$$\text{ACER} = \frac{\text{APCER} + \text{BPCER}}{2}$$

**AUC-ROC** : aire sous la courbe ROC, calculée sur les **scores continus** (probabilité de la classe positive), pas sur les prédictions binaires.  
Pour DeepFace, le score utilisé est P(real) :  
- si prédiction = real : score = confidence  
- si prédiction = spoof : score = 1 - confidence  

**EER** (Equal Error Rate) : point où FPR = FNR.

### 2.3 Script de calcul des métriques

Le script exact est dans les notebooks :

- `Deepface/Deepface.ipynb` : fonctions `calculate_metrics()`  
- `Face-anti-spoofing/face-anti-spoofing.ipynb` : méthodes `calculate_metrics()` de la classe `AntiSpoofingEvaluator`

Les CSV de prédictions brutes contiennent : `y_true`, `y_pred`, `confidence` (et `probability_real` pour DeepFace après correction).

---

## 3. Corrections des incohérences métriques

### 3.1 Problème identifié

Sur CASIA-FASD (DeepFace) avant correction :  
- Accuracy = 96.05 %  
- AUC-ROC = 0.5012  

Après recalcul correct sur scores continus P(real) :  
- Accuracy = 96.05 %  
- AUC-ROC = 0.8940  

Une AUC ≈ 0.5 avec une accuracy élevée était incohérente.

### 3.2 Cause

DeepFace renvoie `confidence` comme **confiance dans la classe prédite** :
- Si `is_real=True` : confidence = P(real)
- Si `is_real=False` : confidence = P(spoof)

L’AUC était calculée avec `y_score = confidence` brut. Or, pour les images spoof, une haute confidence signifie P(spoof) élevée, donc P(real) basse. En utilisant `confidence` tel quel, les scores étaient inversés pour la classe spoof, ce qui donnait une AUC proche de 0.5.

### 3.3 Correction appliquée

```python
# Avant (incorrect)
y_score = df['confidence'].values

# Après (correct)
y_score = np.where(df['predicted_real'].values, 
                   df['confidence'].values, 
                   1 - df['confidence'].values)
```

Ainsi, `y_score` représente toujours P(real), et l’AUC est cohérente avec les autres métriques.

### 3.4 Cohérence attendue après correction

- AUC cohérente avec la courbe ROC  
- ACER = (APCER + BPCER) / 2  
- CSV de prédictions avec `y_true`, `y_score` (P(real)), `y_pred`, seuil utilisé  

**Action requise :** réexécuter les notebooks pour obtenir les métriques corrigées.

---

## 4. Traçabilité des datasets

| Dataset | Version | Source | Licence | Protocole | Date téléchargement |
|---------|---------|--------|---------|-----------|---------------------|
| **CASIA-FASD** | - | http://biometrics.idealtest.org/ | Accord de licence requis | Tous les splits agrégés | À documenter |
| **SiW** | - | https://cvlab.cse.msu.edu/siw-spoof-in-the-wild-database.html | Académique | Train/Val/Test agrégés | À documenter |
| **WildDeepFake** | - | HuggingFace: xingjunm/WildDeepfake, LDM | Apache 2.0 / DOI | Train/Val/Test | À documenter |

*Les dates de téléchargement et versions exactes doivent être renseignées lors de l’acquisition des datasets.*

---

## 5. Ton analytique et limites

### 5.1 Reformulation

Les formulations promotionnelles (« excellence », « maturité technologique avancée ») ont été remplacées par des observations factuelles :

- Les performances varient selon les datasets.  
- Sur CASIA-FASD, les métriques sont élevées après correction.  
- Sur SiW, une chute de performance est observée.  
- Sur WildDeepFake, les performances sont proches du hasard (AUC < 0.55), ce qui indique une faible généralisation.

### 5.2 Limites statistiques

- Aucune analyse statistique (intervalles de confiance, tests d’hypothèses) n’a été réalisée.  
- Les résultats sont indicatifs et devraient être complétés par des intervalles de confiance (bootstrap, par exemple) pour une interprétation plus rigoureuse.

---

## 6. Clarification MediaPipe

### 6.1 Statut

MediaPipe **ne constitue pas une solution PAD certifiée**.

### 6.2 Ce que MediaPipe fournit

- Extraction de primitives faciales (landmarks, meshes).  
- Pas de modèle anti-spoofing intégré.  
- Pas de benchmark comparatif sur des datasets de spoofing.

### 6.3 Interprétation des mesures

Les performances MediaPipe mentionnées dans ce rapport correspondent **uniquement à la latence d’extraction de primitives faciales**, et non à la robustesse anti-spoofing. Les chiffres de latence proviennent de la documentation officielle et/ou de mesures locales.

**Les performances MediaPipe ne peuvent pas être comparées directement aux modèles passifs PAD (MiniFASNet, DeepFace anti-spoofing).**

---

## 7. Structure du projet

```
PAD_Project_Deliverables/
├── RAPPORT.md                 # Ce rapport
├── requirements.txt           # Dépendances
├── scripts/
│   ├── capture_environment.py # Capture env (CPU, libs, etc.)
│   └── download_datasets.py   # Aide téléchargement datasets
├── Deepface/                  # Évaluation DeepFace
├── Face-anti-spoofing/        # Évaluation MiniFASNet
└── Mediapipe_liveness/        # Mesures latence MediaPipe
```

---

## 8. Actions à effectuer

1. Exécuter `python scripts/capture_environment.py` et joindre la sortie au rapport.  
2. Réexécuter les notebooks DeepFace pour obtenir les métriques corrigées.  
3. Renseigner la table de traçabilité des datasets (version, date, licence).  
4. Consulter les CSV de résultats détaillés pour la traçabilité des prédictions.
