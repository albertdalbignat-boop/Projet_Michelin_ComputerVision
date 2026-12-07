# Roadmap du projet

Objectif : détecter un témoin d'usure sur une photo de pneu et estimer le niveau d'usure, puis présenter une démonstration client et un notebook technique (voir le [sujet](docs/Sujet_3_Julien.pdf)).

Mise à jour : 7 décembre 2026. Cochez les cases au fur et à mesure.

## Fait

- [x] Données en place : 1455 images annotées, 8 classes d'usure
- [x] Environnement Python et PyTorch sur GPU (installation décrite dans le [README](README.md))
- [x] Bugs d'entraînement corrigés : double normalisation, plantage avec les versions récentes de NumPy, erreurs masquées
- [x] Étape COCO retirée : le SSD300 de PyTorch est déjà pré-entraîné sur COCO
- [x] Découpage train/val par jour de prise de vue, pour ne pas avoir des photos presque identiques des deux côtés
- [x] Test de 2 époques sur les 293 images de validation : témoin localisé dans 90 % des cas, localisé avec la bonne classe dans 68 % des cas

## Étape 1 : établir la référence

- [x] Commit et push du code corrigé
- [ ] Chaque membre du groupe récupère le code et relance `create_train_val_txt_files.py`, car les listes train/val ne sont pas dans Git
- [ ] Entraînement de 20 époques (15 à 20 min sur une RTX 3060) :

  ```powershell
  python code/ssd_transfer/main.py --output-dir outputs/reference
  ```

- [ ] Reporter les scores dans le [tableau des essais](#tableau-des-essais)

## Étape 2 : bien mesurer les performances

- [ ] Matrice de confusion entre les niveaux d'usure
- [ ] Erreur moyenne d'usure en %, plus parlante que le mAP pour un client
- [ ] Photos de pneus **sans témoin visible**, pour mesurer les fausses alertes : la base actuelle n'en contient aucune
- [ ] Jeu de test : quelques jours de photos mis de côté et utilisés une seule fois, à la fin. Refaire ensuite la référence avec ce nouveau découpage

## Étape 3 : améliorer le détecteur

Un seul changement à la fois, comparé à la référence, avec un dossier `--output-dir` par essai.

- [ ] Ne garder que la meilleure détection par image (sans réentraînement)
- [ ] Augmentation de données : rotations, luminosité, flou
- [ ] Regroupement des classes trop proches ou trop rares (80/90/95/100), à valider avec l'encadrant
- [ ] Compensation du déséquilibre : `temoin:100` représente la moitié des images
- [ ] Si l'estimation de l'usure reste le point faible : un modèle qui localise le témoin, puis un second qui estime l'usure sur l'image recadrée
- [ ] Si le temps le permet : comparaison avec un autre détecteur (Faster R-CNN, YOLO)

## Étape 4 : préparer la restitution

Le notebook et la démonstration peuvent commencer dès la fin de l'étape 1, en parallèle des améliorations.

- [ ] **Notebook technique** : recharger les modèles (`load_checkpoint`), calculer les scores, afficher des exemples réussis et ratés, comparer les essais
- [ ] **Démonstration client** : une application simple où l'on dépose une photo et qui affiche le témoin et le niveau d'usure
- [ ] **Présentation orale** : une partie client et une partie technique
- [ ] Répétition complète, avec une vidéo de la démonstration en secours

## Priorités si le temps manque

1. La référence (étape 1)
2. La matrice de confusion
3. Les trois premières améliorations de l'étape 3
4. Le notebook et une démonstration simple

Sans photos de pneus sans témoin, les fausses alertes ne sont pas mesurées : il faudra le présenter comme une limite.

## Limites connues des données

| Classe | Images | Remarque |
|---|---|---|
| `temoin:100` | 749 | La moitié de la base |
| `temoin:50` | 192 | |
| `temoin:75` | 179 | |
| `temoin:25` | 176 | |
| `temoin:90` | 86 | |
| `temoin:80` | 54 | |
| `temoin:0` | 13 | 7 en train et 6 en val : score peu fiable |
| `temoin:95` | 6 | Toutes du même jour, donc toutes en train : classe non évaluée |

16 images de moins de 300 pixels sont écartées du découpage.

## Tableau des essais

Notez aussi les essais qui échouent : le sujet demande de montrer ce qui a marché ou non. Le mAP et l'AP50 sont dans `ssd300_usure_history.json`, à l'époque du meilleur mAP.

| Essai | Changement | mAP | AP50 | Erreur moyenne d'usure | Conservé ? |
|---|---|---|---|---|---|
| `reference` | SSD300, 20 époques, sans augmentation | | | | |
