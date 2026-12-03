# Détecteur d'images générées par IA - Raphaël Parone

Projet de deep learning : classer une image en réelle ou générée par IA, avec le dataset
[OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) (v2.0, 2026).

## Contenu

```text
.
├── download.py                          # télécharge 9 000 images d'OpenFake, redimensionnées en 144×144
├── commun.py                            # code partagé : données, transformations, modèles
├── 01_exploration_preprocessing.ipynb   # choix du dataset, exploration, train/val/test, normalisation, augmentation
├── 02_entrainement.ipynb                # comparaison des architectures, transfer learning, augmentation
├── 03_evaluation.ipynb                  # test final, matrice de confusion, erreurs, générateurs jamais vus
├── data/                                # créé par download.py et le notebook 01
├── runs/                                # logs TensorBoard
└── checkpoints/                         # poids de la meilleure epoch de chaque modèle
```

## Lancer le projet

Le projet utilise [uv](https://docs.astral.sh/uv/), comme le cours :

```bash
uv sync                          # crée l'environnement (PyTorch, torchvision, TensorBoard…)
uv run python download.py        # télécharge les images (~7 min, ~15-20 Go lus, 340 Mo gardés)
uv run jupyter lab               # puis exécuter les notebooks 01, 02 et 03 dans l'ordre
```

Durées sur un MacBook M5 (GPU `mps`) :

| Étape | Durée |
|---|---|
| `download.py` | ~7 min |
| `01_exploration_preprocessing` | ~20 s |
| `02_entrainement` (6 modèles × 20 epochs) | ~27 min |
| `03_evaluation` | ~15 s |

### TensorBoard

Les courbes de tous les entraînements sont dans `runs/`, un dossier par modèle. Pour les
afficher :

```bash
uv run tensorboard --logdir runs
```

puis ouvrir http://localhost:6006 dans un navigateur. Dans l'onglet Scalars, on coche
les modèles à comparer :

- `loss/train` et `loss/val` : le surapprentissage (la loss de validation remonte alors
  que celle du train continue de baisser) ;
- `accuracy/val` et `auc/val` : les résultats sur la validation ;
- `learning_rate` : la baisse du learning rate (cosine).

La matrice de confusion du modèle final est dans l'onglet Images (run `evaluation`).

## Choix

- Dataset : OpenFake, qui contient des générateurs récents (GPT Image, Nano Banana,
  Midjourney 7, Flux.2…), des métadonnées et un test sur des générateurs absents du
  train. La comparaison avec d'autres datasets est dans le notebook 01.
- Preprocessing : toutes les images sont recadrées en carré, redimensionnées en 144×144
  et enregistrées en PNG, pour que le format et la taille du fichier d'origine ne
  donnent pas la classe. Les images de moins de 144 px de côté (149 photos) sont
  retirées, car il faudrait les agrandir et elles deviendraient floues. Il reste
  8 851 images : 5 497 / 1 178 / 1 179 pour train / validation / test (découpage
  stratifié), plus 997 pour le test hors distribution.
- Normalisation calculée sur le train, augmentation par recadrage aléatoire 128×128 et
  retournement horizontal.
- Modèles : CNN maison, ResNet-18 et EfficientNet-B0 pré-entraînés sur ImageNet ;
  ResNet-18 de zéro, gelé et fine-tuné ; avec et sans augmentation. 20 epochs, AdamW,
  learning rate cosine, early stopping sur l'AUC de validation.

## Résultats

| Modèle | Val. accuracy | Val. AUC | Test accuracy | Test AUC |
|---|---|---|---|---|
| EfficientNet-B0 fine-tuné (modèle choisi) | 79,3 % | 0,875 | 78,5 % | 0,868 |
| ResNet-18 fine-tuné | 79,2 % | 0,861 | 76,5 % | 0,834 |
| ResNet-18 fine-tuné sans augmentation | 76,2 % | 0,839 | 75,6 % | 0,827 |
| ResNet-18 de zéro | 70,0 % | 0,756 | 66,7 % | 0,731 |
| CNN maison | 69,7 % | 0,769 | 67,6 % | 0,750 |
| ResNet-18 gelé + tête linéaire | 65,7 % | 0,735 | 67,3 % | 0,736 |

Sur les générateurs absents du train (split `test` d'OpenFake), le modèle choisi a
74,8 % d'accuracy : il reconnaît 88 % des photos mais ne détecte que 62 % des images IA.
