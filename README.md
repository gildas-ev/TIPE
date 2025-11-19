# TIPE – Routage voile assisté par IA

## Aperçu
Ce projet explore différentes approches de routage (Dijkstra, A\*, algorithme génétique) pour planifier la trajectoire optimale d’un voilier à partir :
- d’une polaire de vitesse (`polaire.Polaire`) ;
- des vents horaires ERA5 (`Map` charge les composantes `u10`/`v10` via `xarray/cfgrib`) ;
- des profondeurs GEBCO (utilisées pour définir les zones navigables).

Le script `main.py` montre comment comparer Dijkstra et A\*, générer un chemin optimisé par l’algorithme génétique (`GA.py`) et visualiser le résultat (matplotlib/folium).

La présentation finale associée au TIPE est disponible dans `beamer.pdf`.

## Données attendues (`data/`)
Crée un dossier `data/` à la racine du projet et place-y :
1. la polaire utilisée (ex. `data/pogo40.txt`) ;
2. les fichiers GEBCO en NetCDF (`.nc`) ;
3. les fichiers ERA5 au format GRIB (`.grib`).

Les chemins des fichiers sont configurés dans `main.py` : ajuste simplement les noms si tu changes de région/campagne. Les scripts supposent que tous ces fichiers sont dans `data/`, même si tu en ajoutes plusieurs variantes (côtes bretonnes, transat, etc.).

## Installation rapide
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation
1. Vérifie les chemins des données dans `main.py`.
2. Lance `python main.py` pour afficher la polaire, la carte navigable et exécuter successivement Dijkstra, A\* et l’algorithme génétique.
3. Les figures matplotlib s’affichent directement ; `Map.show_path_folium` enregistre une carte interactive au format HTML (ex. `Lorient Brest.html`).

Pour automatiser le téléchargement des champs ERA5, le script `download.py` donne un exemple basé sur l’API ECMWF (à activer avec tes identifiants).

## Structure rapide
- `map.py` : chargement des grilles, calculs géométriques, visualisations.
- `polaire.py` : parsing des polaires et tracé du diagramme.
- `GA.py` : algorithme génétique et fonctions utilitaires de mutation/crossover.
- `tools.py` : fonctions mathématiques et manipulation de chemins.
- `latex/`, `images/` : ressources pour la présentation/rapport.
