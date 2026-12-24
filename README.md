# Classification de 10 animaux avec des CNN (PyTorch)

Projet final du cours 420-A19-AS (Collège LaSalle, AEC en apprentissage automatique et IA).
Classification d'environ 26 000 images d'animaux en 10 classes, avec PyTorch sur Kaggle et suivi des expériences avec Weights & Biases.

Le projet compare **quatre modèles** entraînés dans les mêmes conditions :
- Phase 1 : deux CNN entraînés **à partir de zéro** (ResNet18 et MobileNetV3-Small)
- Phase 2 : les mêmes deux architectures avec des poids **pré-entraînés sur ImageNet** (apprentissage par transfert)

## Résultats (5 236 images de validation)

| Modèle | Paramètres entraînés | Exactitude | F1 macro |
|---|---|---|---|
| CNN ResNet18 (à zéro) | 11,2 M | 83,9 % | 0,824 |
| CNN MobileNetV3-Small (à zéro) | 1,5 M | 75,5 % | 0,731 |
| **Transfert ResNet18** | 5 130 | **85,7 %** | **0,845** |
| Transfert MobileNetV3-Small | 601 098 | 83,8 % | 0,823 |

- Le transfert améliore les deux architectures : +1,9 point pour ResNet18, +8,3 points pour MobileNetV3-Small.
- Il converge beaucoup plus vite : 82,5 % de validation dès la première époque pour ResNet18, contre 40,6 % à zéro.
- ResNet18 par transfert n'entraîne que 5 130 paramètres sur 11,2 millions (seule la dernière couche).
- Phase 1 (premier entraînement) : ResNet18 84,0 % et MobileNetV3-Small 75,0 %. Le réentraînement dans le notebook de la phase 2 donne des valeurs à moins d'un point près.

## Méthode
- Données : 26 179 images valides, 10 classes déséquilibrées (1 446 à 4 863 images par classe).
- Séparation stratifiée 80/20 (graine 42) ; moyenne et écart-type calculés sur l'entraînement seulement.
- Images redimensionnées à 128 × 128 ; augmentation de données (recadrage, retournement, rotation, couleurs).
- AdamW (lr 1e-3, weight decay 1e-4), planificateur cosinus, 15 époques, précision mixte.
- Mêmes hyperparamètres, mêmes données et mêmes images de validation pour les quatre modèles.
- Transfert : extracteur de caractéristiques gelé, dernière couche remplacée par une couche à 10 sorties.
- Métriques : exactitude, précision, rappel et F1 (macro), matrices de confusion, F1 par classe.

## Limites
- Un seul entraînement par modèle : les écarts de moins d'un point ne sont pas concluants.
- Meilleure version choisie sur le jeu de validation, sans jeu de test séparé : résultats légèrement optimistes.
- 15 époques : les CNN à zéro progressaient encore.
- Images en 128 px, alors qu'ImageNet utilise du 224 px.
- Une partie des erreurs vient des données (images floues, étiquettes discutables, personnes au premier plan).

## Contenu du dépôt
- `notebooks/` : notebooks Kaggle des phases 1 et 2 (code et sorties)
- `resultats/phase1/` et `resultats/phase2/` : graphiques, tableaux (CSV)
- `presentation/` : diapositives de présentation (PDF)

Les images du jeu de données et les poids entraînés ne sont pas inclus (taille et licence).

## Reproduire
1. Ajouter le jeu de données des animaux dans un notebook Kaggle ([lien du jeu de données]), avec GPU et Internet activés (Internet est nécessaire pour télécharger les poids pré-entraînés).
2. Ajouter la clé `WANDB_API_KEY` dans Kaggle Secrets (facultatif).
3. Exécuter les cellules dans l'ordre.

## Pistes d'amélioration
Fine-tuning complet, résolution 224 × 224 avec la normalisation d'ImageNet, plus d'époques et plusieurs graines, nettoyage des étiquettes douteuses.
