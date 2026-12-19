# ============================================
# ✋ CNN SIGN LANGUAGE ALPHABET CLASSIFIER
# Application Streamlit
# ============================================

import streamlit as st
import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps
import tempfile
import os


# ============================================
# 1. CONFIGURATION DE L'APPLICATION
# ============================================

st.set_page_config(
    page_title="Sign Language Classifier",
    page_icon="✋",
    layout="centered"
)

st.title("✋ CNN Sign Language Alphabet Classifier")

st.write(
    "Importe une image représentant un signe de la main "
    "pour identifier la lettre correspondante."
)

st.divider()


# ============================================
# 2. CORRESPONDANCE ENTRE LES CLASSES ET LES LETTRES
# ============================================

# Dans Sign Language MNIST, les lettres J et Z sont exclues.
# Les indices des classes correspondent directement aux valeurs
# utilisées dans le notebook.

LABELS = {
    0: "A",
    1: "B",
    2: "C",
    3: "D",
    4: "E",
    5: "F",
    6: "G",
    7: "H",
    8: "I",
    # 9 = J (classe exclue)
    10: "K",
    11: "L",
    12: "M",
    13: "N",
    14: "O",
    15: "P",
    16: "Q",
    17: "R",
    18: "S",
    19: "T",
    20: "U",
    21: "V",
    22: "W",
    23: "X",
    24: "Y"
}


# ============================================
# 3. CHARGEMENT DU MODÈLE
# ============================================

@st.cache_resource
def load_model(model_bytes, suffix):
    """
    Charge le modèle Keras une seule fois.
    Le fichier temporaire permet de charger le modèle
    directement depuis les données importées.
    """

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:

            temp_file.write(model_bytes)
            temp_path = temp_file.name

        model = tf.keras.models.load_model(
            temp_path,
            compile=False
        )

        return model

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# ============================================
# 4. PRÉTRAITEMENT DE L'IMAGE
# ============================================

def preprocess_image(image):
    """
    Prépare l'image comme dans le notebook :
    - Conversion en niveaux de gris
    - Redimensionnement en 28 x 28
    - Normalisation entre 0 et 1
    - Ajout des dimensions nécessaires au CNN
    """

    image = ImageOps.exif_transpose(image)

    # Conversion en niveaux de gris
    image = image.convert("L")

    # Redimensionnement
    image = image.resize((28, 28))

    # Conversion en tableau NumPy
    image_array = np.array(image).astype("float32")

    # Normalisation
    image_array = image_array / 255.0

    # Format attendu : (1, 28, 28, 1)
    image_array = image_array.reshape(1, 28, 28, 1)

    return image_array


# ============================================
# 5. SIDEBAR : IMPORTER LE MODÈLE
# ============================================

st.sidebar.header("⚙️ Configuration")

model_file = st.sidebar.file_uploader(
    "Importer le modèle CNN",
    type=["keras", "h5"]
)

model = None

if model_file is not None:

    try:
        # Chargement du modèle
        model = load_model(
            model_file.getvalue(),
            os.path.splitext(model_file.name)[1]
        )

        # Vérification du nombre de classes
        if model.output_shape[-1] != 25:
            st.sidebar.error(
                "Le modèle doit avoir 25 classes en sortie."
            )
            model = None
        else:
            st.sidebar.success("Modèle chargé avec succès !")

    except Exception as e:
        st.sidebar.error(f"Erreur de chargement : {e}")


# ============================================
# 6. IMPORTER UNE IMAGE
# ============================================

st.subheader("📷 Importer une image")

uploaded_image = st.file_uploader(
    "Choisir une image de signe de la main",
    type=["jpg", "jpeg", "png"]
)


# ============================================
# 7. EFFECTUER LA PRÉDICTION
# ============================================

if uploaded_image is not None:

    image = Image.open(uploaded_image)

    st.image(
        image,
        caption="Image importée",
        width=250
    )

    if model is not None:

        if st.button("🔍 Identifier le signe", type="primary"):

            with st.spinner("Analyse de l'image en cours..."):

                # Prétraitement
                processed_image = preprocess_image(image)

                # Prédiction
                predictions = model.predict(
                    processed_image,
                    verbose=0
                )[0]

                # Classe ayant la probabilité la plus élevée
                predicted_class = int(np.argmax(predictions))

                confidence = float(
                    predictions[predicted_class]
                )

                # Affichage du résultat
                st.divider()
                st.subheader("🎯 Résultat de la prédiction")

                if predicted_class in LABELS:

                    predicted_letter = LABELS[predicted_class]

                    st.success(
                        f"Lettre reconnue : {predicted_letter}"
                    )

                    st.metric(
                        "Niveau de confiance",
                        f"{confidence * 100:.2f} %"
                    )

                else:
                    st.warning(
                        "Le modèle a sélectionné une classe "
                        "non utilisée dans le dataset (J)."
                    )

                # Afficher les cinq meilleures prédictions
                st.subheader("📊 Top 5 des prédictions")

                top_indices = np.argsort(predictions)[-5:][::-1]

                for index in top_indices:

                    index = int(index)

                    if index in LABELS:

                        letter = LABELS[index]
                        probability = float(predictions[index])

                        st.write(
                            f"**Lettre {letter}** : "
                            f"{probability * 100:.2f} %"
                        )

                        st.progress(probability)

    else:
        st.info(
            "Importe d'abord ton modèle CNN dans la barre latérale "
            "pour pouvoir effectuer une prédiction."
        )

else:
    st.info("En attente d'une image à analyser.")


# ============================================
# 8. INFORMATIONS SUR LE PROJET
# ============================================

with st.expander("ℹ️ À propos du projet"):

    st.write("""
    Cette application utilise un réseau de neurones convolutif
    (CNN) pour reconnaître les lettres de l'alphabet en langue
    des signes américaine.

    **Caractéristiques du modèle :**

    - Images en niveaux de gris
    - Taille des images : 28 × 28 pixels
    - Architecture : CNN
    - Nombre de classes : 25
    - Lettres exclues : J et Z

    Le modèle a été entraîné sur le dataset Sign Language MNIST.
    """)