# Estimation de l'usure d'un pneumatique

Projet de vision par ordinateur visant à détecter les témoins d'usure de nouvelle génération sur des images de pneumatiques et à estimer le niveau d'usure à partir des marches visibles (75 %, 50 %, 25 % et 0 %).

Le sujet demande une étude de faisabilité, une analyse des performances et une démonstration visuelle du détecteur. Le document de référence est [Sujet_3_Julien.pdf](docs/Sujet_3_Julien.pdf).

## Organisation des fichiers

```text
data/
	tire_wear/      Images et annotations XML du projet
code/
	ssd_transfer/   Script SSD, utilitaires et configuration Python
tools/
	labelImg/       Outil d'annotation
docs/             Sujet du projet
```

Les dossiers de données et l'exécutable LabelImg restent locaux et ne sont pas suivis par Git.

## État du projet

Le dépôt contient un premier prototype de détection par SSD avec transfert d'apprentissage et des utilitaires de préparation des données. Le script `code/ssd_transfer/main.py` part du SSD300 de torchvision, déjà entraîné sur COCO, et l'entraîne sur les annotations de pneumatiques. C'est la référence à laquelle comparer les améliorations suivantes.

## Installation

Prérequis : Python 3.12 ou plus récent. Depuis la racine du dépôt, créez un environnement, puis installez le projet et ses dépendances :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ./code/ssd_transfer
```

PyTorch s'installe séparément selon le matériel. Pour une carte NVIDIA :

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

Pour les autres configurations, voir les [instructions officielles PyTorch](https://pytorch.org/get-started/locally/). `python code/ssd_transfer/utilities/test_gpu.py` vérifie que la carte est détectée.

## Données et entraînement

Les données ne sont pas versionnées dans Git. Placez les images et les fichiers XML dans `data/tire_wear/image_base/`, puis créez les listes d'entraînement et de validation depuis la racine :

```powershell
python code/ssd_transfer/utilities/create_train_val_txt_files.py
```

Les classes, la taille minimale des images et la part de validation se règlent dans `code/ssd_transfer/utilities/parameters.json`. Un même pneu est photographié de nombreuses fois à la suite : le découpage se fait donc par jour de prise de vue, pour que des photos presque identiques ne se retrouvent pas à la fois en entraînement et en validation.

Lancez ensuite l'entraînement :

```powershell
python code/ssd_transfer/main.py --epochs 20 --batch-size 8
```

Le script utilise CUDA si PyTorch la détecte, sinon le CPU. Il enregistre dans `outputs/` (ou dans le dossier donné par `--output-dir`, pour conserver plusieurs expériences) :

- `ssd300_usure_best.pth` : le modèle de meilleur mAP en validation, à recharger avec `load_checkpoint` ;
- `ssd300_usure_final.pth` : le modèle de la dernière époque ;
- `ssd300_usure_history.json` et `ssd300_usure_curves.png` : les pertes et métriques par époque ;
- `prediction_usure.jpg` : un exemple de prédiction.

L'utilitaire `code/ssd_transfer/utilities/subset_coco.py`, fourni avec le prototype initial, extrait un sous-ensemble de COCO. Il n'est plus nécessaire à l'entraînement.

## Suite du travail

Ce README sera complété au fil du projet avec les expériences retenues, les métriques, les limites du détecteur et la procédure de démonstration.