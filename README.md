# Estimation de l'usure d'un pneumatique

Projet de vision par ordinateur visant à détecter les témoins d'usure de nouvelle génération sur des images de pneumatiques et à estimer le niveau d'usure à partir des marches visibles (75 %, 50 %, 25 % et 0 %).

Le sujet demande une étude de faisabilité, une analyse des performances et une démonstration visuelle du détecteur. Le document de référence est [Sujet_3_Julien.pdf](docs/Sujet_3_Julien.pdf).

## Organisation des fichiers

```text
data/
	tire_wear/      Images et annotations XML du projet
	coco_subset/    Sous-ensembles COCO et annotations JSON
	coco/           Données COCO sources, si nécessaires
code/
	ssd_transfer/   Script SSD, utilitaires et configuration Python
tools/
	labelImg/       Outil d'annotation
docs/             Sujet du projet
```

Les dossiers de données et l'exécutable LabelImg restent locaux et ne sont pas suivis par Git.

## État du projet

Le dépôt contient un premier prototype de détection par SSD avec transfert d'apprentissage et des utilitaires de préparation des données. Le script `code/ssd_transfer/main.py` enchaîne actuellement un entraînement COCO puis un entraînement sur les annotations de pneumatiques. C'est un point de départ expérimental, pas encore un pipeline prêt à l'emploi.

## Installation

Prérequis : Python 3.12 (version indiquée dans `code/ssd_transfer/.python-version`). PyTorch et torchvision doivent être installés séparément selon le matériel utilisé (CPU ou CUDA) : [instructions officielles PyTorch](https://pytorch.org/get-started/locally/).

Depuis la racine du dépôt, installez le projet et ses dépendances :

```powershell
python -m pip install -e ./code/ssd_transfer
```

## Données et entraînement

Les données ne sont pas versionnées dans Git. Placez les données du projet sous `data/tire_wear/` : les images et fichiers XML vont dans `image_base/`, et les listes `image_names_train.txt` et `image_names_val.txt` à la racine de `tire_wear/`. L'utilitaire `code/ssd_transfer/utilities/create_train_val_txt_files.py` prépare ces listes à partir de `code/ssd_transfer/utilities/parameters.json`.

Le prototype COCO utilise `data/coco_subset/` avec les dossiers d'images `subset_train_images_2014/`, `subset_valid_images_2014/`, `subset_test_images_2014/` et les annotations dans `train_val_annotations/`. Pour régénérer ce sous-ensemble, placez les données COCO complètes sous `data/coco/` et lancez `code/ssd_transfer/utilities/subset_coco.py` depuis la racine.

Après avoir installé les dépendances et placé les fichiers attendus, lancez depuis la racine :

```powershell
python code/ssd_transfer/main.py
```

Le script utilise CUDA si PyTorch la détecte, sinon le CPU. Les modèles et visualisations sont enregistrés dans `outputs/`.

## Suite du travail

Ce README sera complété au fil du projet avec les expériences retenues, les métriques, les limites du détecteur et la procédure de démonstration.