# ✋ CNN Sign Language Alphabet Classifier

**Reconnaissance des lettres de l'alphabet en langue des signes américaine (ASL) à partir d'images, avec un CNN — et une analyse honnête de ce qui fait vraiment marcher le modèle.**

> **Résultat principal : 99,67 % d'accuracy sur le jeu de test (24 erreurs sur 7 172), top-3 à 100 %,
> et une seule paire de lettres explique 23 des 24 erreurs.**

---

## 📌 Description du projet

Ce projet classifie des images de mains (28 × 28 pixels, niveaux de gris) en **24 lettres** de l'alphabet ASL,
à partir du dataset **Sign Language MNIST**.

L'objectif n'est pas seulement d'obtenir un bon score, mais de répondre à trois questions :

1. **Qu'est-ce qui fait progresser la performance** — les données, la représentation, ou l'architecture ?
2. **Où le modèle échoue-t-il**, et pourquoi ?
3. **Un modèle pré-entraîné** (VGG16) fait-il mieux qu'un CNN conçu pour ce problème ?

Le notebook est entièrement exécuté, avec ses sorties, ses figures et ses interprétations.

---

## 📂 Dataset

**Sign Language MNIST** — deux fichiers CSV (`label` + `pixel1` … `pixel784`).

| Caractéristique | Valeur |
|---|---|
| Images d'entraînement | 27 455 |
| Images de test | 7 172 |
| Dimensions | 28 × 28 pixels, niveaux de gris |
| Classes | **24** (A–Z sans J ni Z, qui exigent un mouvement) |
| Images identiques entre train et test | **0** (fuite vérifiée par empreinte) |
| Classe la plus petite / la plus grande (train) | 957 (E) / 1 294 (R) — ratio 1,35 |
| Classe majoritaire (test) | 6,94 % → plancher d'un classifieur naïf |

**Particularité essentielle** : ce ne sont **pas** des pictogrammes binaires comme le MNIST classique, mais des
**photographies recadrées** (fond clair, main plus foncée, exposition variable). Toute la stratégie de
prétraitement en découle.

---

## 🧹 Audit et analyse exploratoire

* Valeurs manquantes, doublons, images vides : contrôlés et tabulés.
* **Distribution des classes** : quasi équilibrée (ratio 1,35) → aucun rééquilibrage nécessaire.
* **Image moyenne par classe** : les silhouettes des gestes ressortent nettement, l'éclairage se moyenne.
* **Écart-type spatial** : la variabilité est **plus forte sur les bords** (gradient 0,0186) que **au centre**
  (0,0078) — les mains débordent souvent du cadre. Aucun pixel n'est toujours noir.
* **Intensités** : distributions train/test superposables (moyenne 0,625 vs 0,630) → **pas de décalage de
  domaine**, mais **32 % des images** s'écartent de plus de 0,10 de la médiane d'exposition.
* **Morphologie** : bbox médiane = 73 % du cadre, taux d'encre médian 20 % ; les lettres compactes (S, M, V)
  s'opposent aux lettres étalées (P, Q, W).

---

## 🛠️ Feature engineering

### 1. Prétraitement de l'éclairage (section 3)

Quatre variantes comparées avec un classifieur identique, chacun choisissant **sa propre régularisation** :

| Prétraitement | Accuracy (ridge, 8k images) |
|---|---:|
| **CLAHE** (égalisation adaptative locale) | **42,68 %** |
| z-score par image | 38,04 % |
| z-score global | 38,01 % |
| brut | 37,90 % |

**Interprétation** : les normalisations globales sont **neutres** (transformation affine absorbée par le biais
du modèle ou par BatchNorm), tandis que CLAHE apporte **+4,8 points** parce qu'il renforce le **contraste local**
— c'est-à-dire les contours des doigts, seul signal réellement discriminant. CLAHE est retenu pour tout le reste
du pipeline.

### 2. Descripteurs de forme (section 4)

* **HOG** : 1 296 dimensions par image (orientations de gradients, normalisation par bloc).
* **8 features géométriques interprétables** : exposition, contraste, taux d'encre, centre de masse,
  symétrie, densités de contours.

Le pouvoir discriminant individuel (eta²) est dominé par les **contours** (`contours_v` = 0,530,
`contours_h` = 0,406) et non par la position ou la symétrie (0,12). Aucune feature seule ne dépasse 0,53 : il
faut une description spatiale riche.

**ACP / t-SNE** : les 2 premières composantes ne captent que 11,8 % de la variance et les classes se chevauchent
en projection linéaire ; le t-SNE révèle en revanche des îlots séparés → les classes sont séparables **par une
frontière non linéaire**. C'est l'argument du CNN.

### 3. Augmentation (section 6)

Rotation ±8°, translation ±8 %, zoom ±8 % — et **pas de miroir horizontal**, volontairement : en ASL, une lettre
retournée n'est plus cette lettre, l'augmentation miroir injecterait du bruit d'étiquette.

---

## ⚖️ Baseline classique : où se situe la barre ?

| Représentation | Accuracy | Gain vs précédent |
|---|---:|---:|
| Classe majoritaire (référence naïve) | 6,94 % | — |
| Ridge sur pixels bruts | 39,63 % | +32,7 pts |
| Ridge sur pixels + CLAHE | 41,89 % | +2,3 pts |
| **Ridge sur HOG + géométrie (1 304 dim)** | **89,91 %** | **+48,0 pts** |

**Interprétation** : sur des images de 28 × 28, **la représentation compte plus que le classifieur**. Le même
modèle linéaire passe de 42 % à 90 % selon les features. 89,91 % devient donc la barre que le CNN doit battre.

---

## 🧠 Modèle CNN

### Architecture

| Bloc | Configuration |
|---|---|
| Entrée | 28 × 28 × 1 |
| Conv 1 | 32 filtres 3 × 3, ReLU, BatchNorm, MaxPool 2 × 2, Dropout 0,20 |
| Conv 2 | 64 filtres 3 × 3, ReLU, BatchNorm, MaxPool 2 × 2, Dropout 0,25 |
| Conv 3 | 128 filtres 3 × 3, ReLU, BatchNorm, MaxPool 2 × 2, Dropout 0,30 |
| Agrégation | GlobalAveragePooling (au lieu de Flatten) |
| Tête | Dense 128 ReLU, Dropout 0,40, Dense 24 Softmax |

**113 176 paramètres** (contre 243 481 pour la version précédente). L'agrégation globale réduit la taille de la
tête et donc le surapprentissage.

### Entraînement

* Optimiseur Adam (lr = 1e-3), perte `sparse_categorical_crossentropy`.
* Split **train / validation 85 / 15** stratifié ; le test n'est **jamais** utilisé avant l'évaluation finale.
* Augmentation appliquée **au train uniquement**.
* EarlyStopping (patience 5, restauration des meilleurs poids) + ReduceLROnPlateau.
* 30 epochs maximum → **arrêt à 25 epochs**, **6,4 min** sur 2 cœurs CPU.

---

## 📊 Résultats

### CNN — jeu de test (7 172 images)

| Métrique | Valeur |
|---|---:|
| Accuracy | **99,67 %** |
| Macro-F1 | 0,9954 |
| Top-3 accuracy | **100,00 %** |
| Erreurs | **24** |
| Rappel minimal (classe V) | 0,934 |
| Précision minimale (classe R) | 0,862 |

### Analyse des erreurs

| Vraie | Prédite | Nombre |
|---|---|---:|
| **V** | **R** | **23** |
| H | G | 1 |

**Interprétation** : `V` et `R` partagent la même structure (index et majeur tendus) et ne diffèrent que par le
**croisement des doigts**, invisible à 28 × 28. **Le facteur limitant est la résolution des données, pas le
modèle.** Grad-CAM confirme que le réseau regarde la bonne zone (les doigts) : l'information manquante n'y est
simplement pas représentable.

### Calibration et rejet

| Seuil de confiance | Images conservées | Accuracy sur ces images |
|---|---:|---:|
| 0,5 | 99,8 % | 99,73 % |
| 0,9 | 98,5 % | **100,00 %** |
| 0,99 | 95,6 % | **100,00 %** |

Confiance moyenne : 0,9959 (correct) vs 0,6980 (erreurs) ; ECE ≈ 0,051. **Refuser 1,5 % des images les moins
sûres suffit à obtenir zéro erreur** : c'est la conclusion la plus directement actionnable du projet.

---

## 🔍 Transfer learning : VGG16

Backbone **gelé** (14,7 M de paramètres pré-entraînés sur ImageNet), extraction des descripteurs en une passe
(512 dimensions, 89 s), puis entraînement d'une petite tête dense.

| Modèle | Paramètres entraînés | Accuracy test |
|---|---:|---:|
| VGG16 gelé + tête | 137 496 | 96,37 % |
| **CNN maison** | **113 176** | **99,67 %** |

**Interprétation** : VGG16 reste **3,3 points derrière** un CNN 130 fois plus petit. Trois causes : la
**résolution** (filtres appris sur 224 × 224, appliqués ici à 32 × 32), le **domaine** (ImageNet ≠ silhouettes de
mains) et la **granularité** (512 nombres pour résumer tout le geste). Le transfer learning donne 96 %
« gratuitement », mais ne remplace pas un modèle adapté.

---

## ⚙️ Recherche d'hyperparamètres

Recherche **écrite à la main** (8 configurations × 2 folds stratifiés × 8 epochs, sur 6 000 images) :

| Filtres | Dropout | LR | CV accuracy |
|---:|---:|---:|---:|
| **32** | **0,20** | **1e-3** | **70,73 % ± 11,07** |
| 32 | 0,35 | 1e-3 | 58,88 % |
| 16 | 0,20 | 1e-3 | 48,08 % |
| 16 | 0,35 | 1e-3 | 45,35 % |
| 32 | 0,20 | 1e-4 | 24,65 % |

Le **learning rate** et le **nombre de filtres** dominent ; le dropout est presque sans effet. Réentraînée
12 epochs sur ces 6 000 images, la meilleure configuration atteint **84,63 %** sur le test — 15 points sous le
modèle principal, uniquement à cause du **budget** (4 × moins d'images, 2 × moins d'epochs).

> **Note méthodologique.** `GridSearchCV` + SciKeras a été essayé puis écarté : tous les scores tombaient au
> niveau du hasard (~7 %) parce que les **statistiques mobiles de BatchNorm** n'ont pas le temps de converger sur
> des entraînements aussi courts. Corrigé (`momentum=0,9`) et documenté dans le notebook.

---

## 🏁 Comparaison finale

| Rang | Modèle | Accuracy | Écart vs CNN |
|---:|---|---:|---:|
| 1 | **CNN maison (augmenté)** | **99,67 %** | — |
| 2 | VGG16 gelé + tête | 96,37 % | −3,3 pts |
| 3 | Ridge sur HOG + géométrie | 89,91 % | −9,8 pts |
| 4 | CNN tuné (6k images) | 84,63 % | −15,0 pts |
| 5 | Ridge sur pixels + CLAHE | 41,89 % | −57,8 pts |
| 6 | Ridge sur pixels bruts | 39,63 % | −60,0 pts |
| 7 | Classe majoritaire | 6,94 % | −92,7 pts |

Les erreurs des deux familles de modèles sont **disjointes** : HOG échoue sur 724 images que le CNN réussit, et
le CNN n'échoue que sur 24 images que HOG réussit. Le CNN domine, mais les deux approches ne « voient » pas la
même chose.

---

## 🚀 Installation et exécution

### 1. Dépendances

```bash
pip install tensorflow pandas numpy matplotlib seaborn scikit-learn scikit-image
```

> `scikeras` n'est **plus** requis (la recherche d'hyperparamètres est écrite à la main).

### 2. Données

Placer les deux CSV à la racine :

```text
sign_mnist_train.csv
sign_mnist_test.csv
```

### 3. Exécution

```bash
jupyter notebook
```

Ouvrir `sign-mnist.ipynb` et exécuter les cellules **dans l'ordre**.

**Durée observée** (2 cœurs CPU, sans GPU) : ~20 min au total, dont 6,4 min pour le CNN, 89 s pour l'extraction
des descripteurs VGG16 et 3,4 min pour la recherche d'hyperparamètres. Une connexion Internet est nécessaire au
premier chargement des poids ImageNet.

**Reproductibilité** : `SEED = 42` (`keras.utils.set_random_seed`), splits stratifiés, versions figées ci-dessous.

| Bibliothèque | Version utilisée |
|---|---|
| Python | 3.12 |
| TensorFlow | 2.17.0 |
| Keras | 3.15.1 |
| NumPy | 1.26.4 |
| pandas | 3.0.6 |
| scikit-learn | 1.9.1 |

---

## 📁 Organisation du projet

```text
sign-language-cnn/
│
├── sign-mnist.ipynb          # Notebook complet, exécuté (sorties + interprétations)
├── sign_mnist_train.csv
├── sign_mnist_test.csv
├── models/
│   └── asl_cnn.keras         # Modèle sauvegardé (1,4 Mo), rechargé en section 13
└── README.md
```

---

## 📈 Limites

* Le jeu de test provient de la **même source** que l'entraînement : les 99,67 % ne préjugent pas de la
  robustesse sur de vraies photos (fond, peau, éclairage, cadrage variés).
* **J et Z sont absents** : ils exigent une séquence vidéo, hors du périmètre d'une classification statique.
* La résolution 28 × 28 **plafonne intrinsèquement** la tâche : les 23 confusions V → R ne disparaîtront pas
  avec un modèle plus profond.
* La recherche d'hyperparamètres porte sur un **sous-échantillon** ; elle classe les configurations, elle ne
  produit pas le modèle final.
* Le prétraitement CLAHE a été validé avec un modèle **linéaire** ; son effet propre sur le CNN n'a pas été
  isolé par une ablation dédiée.

---

## 🔭 Pistes

1. **Résolution** : réentraîner à 64 × 64 ou 96 × 96 pour lever la confusion V/R (données à ré-échantillonner).
2. **Architectures modernes** : MobileNetV3 / EfficientNet-B0 à 96 × 96, ou un Vision Transformer compact.
3. **Ensembles et TTA** (test-time augmentation).
4. **Détection de la main** en amont (MediaPipe) pour passer à de vraies photos.
5. **Déploiement** : export TensorFlow Lite / ONNX, application mobile ou webcam.
6. **Lettres dynamiques (J, Z)** : CNN + LSTM/GRU sur séquences vidéo.
7. **Classe de rejet** : intégrer le seuil de confiance (§8.3) comme sortie officielle du système.

---

## 👤 Auteur

**Alex Alkhatib**

Projet Deep Learning — Reconnaissance de l'alphabet en langue des signes américaine (ASL).

## 📄 Licence

MIT License

Copyright (c) 2025 Alex Alkhatib
