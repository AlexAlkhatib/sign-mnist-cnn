# ✋ CNN Sign Language Alphabet Classifier

**Reconnaissance des lettres de l'alphabet en langue des signes américaine (ASL) à partir d'images grâce au Deep Learning et aux réseaux de neurones convolutifs (CNN).**

## 📌 Description du projet

Ce projet consiste à développer un modèle de Deep Learning capable de reconnaître les lettres de l'alphabet de la langue des signes américaine (*American Sign Language – ASL*) à partir d'images de mains.

Il s'appuie sur le dataset **Sign Language MNIST**, composé d'images en niveaux de gris de 28 × 28 pixels.

Le projet explore plusieurs approches de classification d'images :

- Analyse exploratoire et prétraitement des données.
- Normalisation et restructuration des images.
- Construction et entraînement d'un réseau de neurones convolutif (CNN).
- Optimisation de l'entraînement avec EarlyStopping.
- Évaluation des performances et analyse des prédictions.
- Transfer Learning avec VGG16 pré-entraîné sur ImageNet.
- Recherche d'hyperparamètres avec GridSearchCV et SciKeras.

L'objectif est de comparer un CNN développé spécifiquement pour ce problème avec une architecture profonde pré-entraînée.

## 📂 Dataset

**Dataset :** Sign Language MNIST

Le dataset est composé de deux fichiers CSV :

- `sign_mnist_train.csv` : données d'entraînement.
- `sign_mnist_test.csv` : données de test.

| Caractéristique | Valeur |
|---|---|
| Images d'entraînement | 27 455 |
| Images de test | 7 172 |
| Dimensions originales | 28 × 28 pixels |
| Nombre de pixels | 784 |
| Format | Niveaux de gris |
| Nombre de lettres représentées | 24 |

### Structure des données

Chaque ligne représente une image de main.

- `label` : classe correspondant à la lettre.
- `pixel1` à `pixel784` : intensité des pixels, comprise entre 0 et 255.

Les lettres **J et Z sont exclues** du dataset original, car elles nécessitent un mouvement pour être représentées correctement.

Les labels conservent leurs indices d'origine : les classes vont de 0 à 24, avec l'indice 9 absent.

## 🧹 Prétraitement des données

### 1. Chargement des données

Les fichiers CSV sont chargés avec Pandas :

```python
x_train = pd.read_csv("./sign_mnist_train.csv")
x_test = pd.read_csv("./sign_mnist_test.csv")
```

La colonne `label` est séparée des données représentant les pixels.

### 2. Transformation en images

Les 784 pixels de chaque ligne sont restructurés en images de 28 × 28 pixels.

### 3. Normalisation

Les valeurs des pixels sont converties en nombres flottants et normalisées entre 0 et 1 :

```python
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
```

### 4. Reshape pour le CNN

Les images sont adaptées au format attendu par TensorFlow/Keras :

```python
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)
```

Le dernier axe correspond au canal de couleur (grayscale).

### 5. Encodage des labels

Les labels sont convertis en représentation One-Hot Encoding :

```python
y_train = to_categorical(y_train, num_classes=25)
y_test = to_categorical(y_test, num_classes=25)
```

## 🧠 Modèle CNN personnalisé

### Architecture

Un réseau de neurones convolutif a été développé spécifiquement pour la reconnaissance des signes.

Il comprend trois blocs convolutionnels :

| Couche | Configuration |
|---|---|
| Input | 28 × 28 × 1 |
| Conv2D | 32 filtres, noyau 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Dropout | 0.25 |
| Conv2D | 64 filtres, noyau 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Dropout | 0.25 |
| Conv2D | 128 filtres, noyau 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Dropout | 0.30 |
| Flatten | Vectorisation |
| Dense | 128 neurones, ReLU |
| Dropout | 0.40 |
| Output | 25 neurones, Softmax |

Le modèle possède **243 481 paramètres entraînables**.

### Compilation

Le modèle utilise :

- Optimiseur : Adam.
- Learning rate : 0.001.
- Fonction de perte : Categorical Crossentropy.
- Métrique : Accuracy.

### Entraînement

L'entraînement est configuré avec :

- 30 epochs maximum.
- Batch size : 64.
- Validation split : 20 %.
- EarlyStopping avec une patience de 5 epochs.
- Restauration des meilleurs poids avec `restore_best_weights=True`.

Cette stratégie permet de limiter le surapprentissage et de conserver les meilleurs poids obtenus pendant l'entraînement.

## 📊 Évaluation du CNN

Le modèle est évalué sur les 7 172 images du jeu de test.

<details>
<summary>Résultats du modèle CNN</summary>

| Métrique | Résultat |
|---|---:|
| Test Loss | 0.1646 |
| Test Accuracy | **97.00 %** |

</details>

L'accuracy est également vérifiée avec `accuracy_score` de Scikit-Learn.

Une matrice de confusion est générée afin d'analyser les prédictions correctes et les erreurs de classification.

Le notebook permet également de visualiser les premières prédictions en comparant la lettre prédite avec la véritable lettre.

## 🔍 Transfer Learning avec VGG16

### Pourquoi VGG16 ?

Une deuxième approche est explorée avec **VGG16**, un réseau de neurones convolutif pré-entraîné sur ImageNet.

L'objectif est de comparer les performances d'un modèle pré-entraîné avec celles du CNN personnalisé.

### Adaptation des données

VGG16 attend des images RGB à trois canaux.

Les images originales en niveaux de gris sont donc converties en trois canaux en répétant la même information :

```python
x_train_vgg16 = np.repeat(x_train, 3, axis=-1)
x_test_vgg16 = np.repeat(x_test, 3, axis=-1)
```

Les images sont ensuite redimensionnées de 28 × 28 à 32 × 32 pixels à l'aide de `Resizing`.

### Architecture

Le modèle utilise :

- VGG16 avec les poids pré-entraînés sur ImageNet.
- `include_top=False` pour supprimer la tête de classification originale.
- Les couches du backbone sont gelées (`trainable=False`).
- Une couche Flatten.
- Une couche Dense de 128 neurones avec activation ReLU.
- Une couche de sortie Softmax de 25 neurones.

Seules les nouvelles couches de classification sont entraînables.

### Entraînement

- Optimiseur : Adam.
- Fonction de perte : Categorical Crossentropy.
- Nombre d'epochs : 10.
- Validation split : 20 %.

### Résultats VGG16

| Métrique | Résultat |
|---|---:|
| Test Loss | 0.1928 |
| Test Accuracy | **94.55 %** |

## ⚖️ Comparaison des modèles

Les deux architectures sont évaluées sur le même jeu de test.

| Modèle | Accuracy Test |
|---|---:|
| CNN personnalisé | **97.00 %** |
| VGG16 (Transfer Learning) | 94.55 % |

### Conclusion

Le CNN personnalisé obtient les meilleures performances avec une accuracy de 97 %.

Malgré sa profondeur et ses poids pré-entraînés, VGG16 n'améliore pas les résultats sur ce dataset.

Cette comparaison montre qu'une architecture CNN adaptée à un problème spécifique peut être plus efficace qu'un réseau profond pré-entraîné, notamment lorsque les images sont de faible résolution et que le problème de classification est relativement ciblé.

## 🔧 Recherche d'hyperparamètres avec GridSearchCV

Une dernière partie du notebook explore l'optimisation des hyperparamètres avec **GridSearchCV et SciKeras**.

Une fonction `create_cnn_model_tuning()` permet de construire un CNN configurable.

### Hyperparamètres testés

| Paramètre | Valeurs testées |
|---|---|
| Activation | ReLU, Sigmoid |
| Optimizer | Adam, RMSprop |
| Nombre de filtres de base (`nb_units`) | 64, 128 |
| Dropout rate | 0.25, 0.35 |
| Learning rate | 0.001, 0.0001 |

La recherche utilise :

- GridSearchCV.
- Validation croisée à 3 folds.
- Accuracy comme métrique de sélection.
- 10 epochs par entraînement.
- Batch size de 64.
- `refit=True` pour réentraîner le meilleur estimateur sur les données fournies.

Cette grille représente 32 combinaisons d'hyperparamètres et jusqu'à 96 entraînements pour la validation croisée, hors réentraînement final.

**Remarque :** cette section constitue une expérimentation complémentaire. Les résultats chiffrés de la recherche ne sont pas documentés dans les sorties enregistrées du notebook. Le meilleur score et les meilleurs paramètres doivent donc être vérifiés après exécution.

Le notebook prévoit également une évaluation du meilleur modèle et sa sauvegarde sous le nom `model.pkl` avec Joblib.

## 🚀 Technologies utilisées

- **Python 3.x**
- **TensorFlow / Keras** : création et entraînement des réseaux de neurones.
- **Scikit-Learn** : métriques et GridSearchCV.
- **SciKeras** : intégration Keras et Scikit-Learn.
- **Pandas** : manipulation des données.
- **NumPy** : traitement des tableaux et des images.
- **Matplotlib** : visualisation des images et des résultats.
- **Seaborn** : visualisation des courbes et graphiques.
- **Joblib** : sauvegarde du modèle dans la partie optimisation.

## ▶️ Installation et exécution

### 1. Cloner le dépôt

```bash
git clone https://github.com/username/sign-language-cnn.git
cd sign-language-cnn
```

### 2. Installer les dépendances

```bash
pip install tensorflow pandas numpy matplotlib seaborn scikit-learn scikeras joblib
```

### 3. Ajouter les fichiers du dataset

Placer les deux fichiers CSV à la racine du projet :

```text
sign_mnist_train.csv
sign_mnist_test.csv
```

### 4. Lancer le notebook

Ouvrir Jupyter Notebook :

```bash
jupyter notebook
```

Puis ouvrir :

```text
sign-mnist.ipynb
```

Exécuter les cellules dans l'ordre pour effectuer le prétraitement, entraîner les modèles, évaluer leurs performances et lancer les expérimentations.

**Prérequis :** une connexion Internet peut être nécessaire lors du premier chargement des poids ImageNet de VGG16.

## 📁 Organisation du projet

```text
sign-language-cnn/
│
├── sign-mnist.ipynb
│
├── sign_mnist_train.csv
├── sign_mnist_test.csv
│
├── model.pkl              # Généré par la partie GridSearchCV
│
└── README.md
```

## 📈 Améliorations possibles

Plusieurs pistes peuvent être envisagées pour aller plus loin :

- Ajouter la reconnaissance des lettres J et Z grâce à l'analyse de séquences vidéo.
- Tester des architectures modernes comme EfficientNet ou MobileNetV3.
- Améliorer la généralisation du modèle sur des images réelles.
- Ajouter des techniques d'augmentation de données.
- Développer une interface interactive avec Streamlit.
- Intégrer une reconnaissance en temps réel à partir d'une webcam.
- Déployer le modèle sur mobile avec TensorFlow Lite.

## 👤 Auteur

**Alex Alkhatib**

Projet Deep Learning — Reconnaissance de l'alphabet en langue des signes américaine (ASL).

## 📄 Licence

MIT License

Copyright (c) 2025 Alex Alkhatib
