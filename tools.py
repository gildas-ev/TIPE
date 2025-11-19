import numpy as np
import math
import time

### outils mathématiques
def norme(vect):
   return np.sqrt(vect[0]**2+vect[1]**2)

def produit_scalaire(vect1, vect2):
   return vect1[0]*vect2[0]+vect1[1]*vect2[1]

def distance_euclidienne(vect1, vect2):
   x1, y1 = vect1
   x2, y2 = vect2
   return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def distance_manhattan(vect1, vect2):
   return np.abs(vect1[0]-vect2[0])+np.abs(vect1[1]-vect2[1])

def angle_entre_points(p1, p2, p3):
   angle = math.atan2(p3[1]-p2[1], p3[0]-p2[0]) - math.atan2(p1[1]-p2[1], p1[0]-p2[0])
   return abs(angle)

def distribution(n, sp=2):
   """Temperature compris entre 1 (uniforme) et 2 (décroissance linéaire)"""
   distrib = [(sp-(2*sp-2)*(i-1)/(n-1))/n for i in range(1, n+1)]
   return distrib

### fonctions pour modifier la résolution spatiale des données
def rebin(a, shape):
   sh = shape[0],a.shape[0]//shape[0],shape[1],a.shape[1]//shape[1]
   return a.reshape(sh).mean(-1).mean(1)

def moyenne_sub_grid(grille, i_ligne, i_col, facteur):
   """Retourne la moyenne du sous-carré de taille 'facteur' de la grille
   en position (i_ligne, i_col) nord ouest"""
   height, width = np.shape(grille)
   somme = 0
   nb = 0
   for row in range(i_ligne, min(i_ligne+facteur, height)):
      for col in range(i_col, min(i_col+facteur, width)):
         somme += grille[row][col]
         nb += 1
   if nb == 0:
      raise("Division par 0", i_ligne, i_col)
   return somme/nb

def moyenne_sub_navigable(navigable, i_ligne, i_col, facteur):
   """Retourne si le sous-carré de taille facteur de la grille
   en postion (i_ligne, i_col) nord ouest est navigable"""
   avg = moyenne_sub_grid(navigable, i_ligne, i_col, facteur)
   if avg > 0:
      return 1
   return -1

def reduction_definition(navigable, facteur):
   """Réduit la résolution du plan navigable du facteur voulu"""
   nb_lignes, nb_cols = np.shape(navigable)

   navigable_reduit = np.zeros(shape=(nb_lignes//facteur, nb_cols//facteur))

   for i_ligne in range(nb_lignes//facteur-1):
      for i_col in range(nb_cols//facteur-1):
         navigable_reduit[i_ligne][i_col] = moyenne_sub_navigable(navigable,
                                                                  i_ligne*facteur,
                                                                  i_col*facteur, facteur)

   return navigable_reduit

### fonctions pour manipuler les chemins
def retrive_path(prev, start, end, safety=5000):
   """Retrace le chemin de start à end à partir des déplacements
   du bateau enregistrés dans prev"""
   path = [end]
   tmp = end

   while safety > 0 and tmp != start: # Safety évite une boucle infinie
      safety -= 1
      du, dv = prev[tmp[1]][tmp[0]]
      tmp = (tmp[0]-du, tmp[1]-dv)
      path.append(tmp)
   
   if safety == 0:
      print(f"Safety : retrive path (depth >= {safety})")
      return path
   
   path.reverse()
   return path

def resize_path(map, NW_FACTEUR, path):
   """Modifie les coordonnées du chemin pour qu'il corresponde
   à une résolution NW_FACTEUR de la carte"""
   return [(i*map.FACTEUR//NW_FACTEUR, j*map.FACTEUR//NW_FACTEUR) for (i, j) in path]

### fonction pour la simulation
def boat_speed(x_NAV, y_NAV, t, direction, pol, map):
   """Vitesse du bateau aux coordonnées à un instant t (seconde) dans une direction"""
   angle = map.angle_attaque(x_NAV, y_NAV, t, direction)
   x_ERA5, y_ERA5 = map.closest_wind_measure(x_NAV, y_NAV)
   w_speed = map.wind_speed(x_ERA5, y_ERA5, t)

   return pol.speed(w_speed, angle)