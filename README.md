# CNN-VISION-RECONNAISSANCES-DES-ANIMAUX
pytorch, cnn, image-classification, deep-learning, kaggle, resnet, mobilenet, transfer-learning
# Classification de 10 animaux avec des CNN (PyTorch)

Projet final Académique (apprentissage automatique et IA).
Classification d'environ 26 000 images d'animaux en 10 classes, avec PyTorch sur Kaggle et suivi des expériences avec Weights & Biases.

## Phase 1 : deux CNN entraînés à partir de zéro

| Modèle | Paramètres | Exactitude (validation) | F1 macro | Temps d'entraînement |
|---|---|---|---|---|
| ResNet18 | 11,2 M | 84,0 % | 0,824 | 17 min |
| MobileNetV3-Small | 1,5 M | 75,0 % | 0,724 | 17 min |

Confusions principales : chat vers chien (12 % pour ResNet18, 28 % pour MobileNetV3), vache vers cheval (9 % et 15 %).

## Méthode
- Données : 26 179 images valides, 10 classes déséquilibrées (1 446 à 4 863 images par classe).
- Séparation stratifiée 80/20 (graine 42) ; moyenne et écart-type calculés sur l'entraînement seulement.
- Images redimensionnées à 128 × 128 ; augmentation de données (recadrage, retournement, rotation, couleurs).
- AdamW (lr 1e-3, weight decay 1e-4), planificateur cosinus, 15 époques, précision mixte.
- Métriques : exactitude, précision, rappel et F1 (macro), matrices de confusion.

## Contenu du dépôt
- `phase1_cnn_animaux.ipynb` : notebook complet (code et sorties)
- `resultats/` : courbes d'apprentissage, matrices de confusion, historiques (`history.json`)
- `presentation/` : diapositives de la présentation (PDF)

Les images du jeu de données et les poids entraînés ne sont pas inclus (taille et licence).

## Données
1. le jeu de données des animaux: /kaggle/input/datasets/soumahilayeo/dataset-animal
2. la clé `WANDB_API_KEY` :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

## Phase 2
Apprentissage par transfert (ResNet18 et MobileNetV3-Small pré-entraînés sur ImageNet) et comparaison des 4 modèles : à venir.
