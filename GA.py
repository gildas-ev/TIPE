from random import randint, randrange

from tools import *
from map import *
from polaire import *

SCORE_INF = 2147483648

### fonctions utilitaires de tri et d'evaluation
def sort_pop(pop, scores):
    """Trie la population en fonction du score calcule"""
    tuples = [(indiv, scores[i]) for i, indiv in enumerate(pop)]
    tuples.sort(key=lambda t: t[1])
    pop = [t[0] for t in tuples]
    scores = [t[1] for t in tuples]

    return pop, scores

def evaluate(map, pol, path):
    """Calcule le temps necessaire pour parcourir un chemin"""
    travel_time = 0
    for i in range(0, len(path)-1):
        x1_NAV, y1_NAV = path[i]
        x2_NAV, y2_NAV = path[i+1]
        x_ERA5, y_ERA5 = map.closest_wind_measure(x1_NAV, y1_NAV)
        
        distance = map.distance_ortho(x1_NAV, y1_NAV, x2_NAV, y2_NAV) # en mile
        try:
            # conversion m/s en kn
            w_speed = map.wind_speed(x_ERA5, y_ERA5, travel_time)*1.944
        except:
            return SCORE_INF
        angle = map.angle_attaque(x1_NAV, y1_NAV, travel_time, (x2_NAV-x1_NAV, y2_NAV-y1_NAV))
        vitesse = pol.speed(w_speed, angle) # en kn (mile/h)
        
        if vitesse == 0:
            return SCORE_INF
        
        dt = int(np.round(distance/vitesse*3600))
        travel_time += dt
        
    return travel_time

### fonctions pour creer une population initiale
table = set()
def gen_path_discret(map, x_start, y_start, x_end, y_end, resolution, root=True):
    """Renvoie un chemin navigable (en coordonnees) entre deux points (inclus)"""
    if root:
        table.clear()
    if (x_start, y_start, x_end, y_end) in table:
        raise RecursionError
    table.add((x_start, y_start, x_end, y_end))

    if abs(x_end-x_start)+abs(y_end-y_start) <= resolution:
        return [(x_start, y_start), (x_end, y_end)]
    
    x_mid = round((x_start+x_end)/2)
    y_mid = round((y_start+y_end)/2)
    vect_normal = (y_start-y_end, x_end-x_start)
    i = 0
    if vect_normal[0] == 0: # cas particulier
        while True:
            x_pt = x_mid
            y_pt = y_mid + i
            if map.navigable[y_pt][x_pt] == 1:
                break
            
            y_pt = y_mid - i
            if map.navigable[y_pt][x_pt] == 1:
                break
            i += 1
    
    else: # Bresenham
        while True:
            D = vect_normal[1]/vect_normal[0]
            x_pt = x_mid + i
            y_pt = round(D*(x_pt-x_mid) + y_mid)
            if map.navigable[y_pt][x_pt] == 1:
                break

            x_pt = x_mid - i
            y_pt = round(D*(x_pt-x_mid) + y_mid)
            if map.navigable[y_pt][x_pt] == 1:
                break
            i += 1

    debut = gen_path_discret(map, x_start, y_start, x_pt, y_pt, resolution, False)
    fin = gen_path_discret(map, x_pt, y_pt, x_end, y_end, resolution, False)
    
    return debut[:-1]+fin

def gen_random_path(map, path, spread):
    """Genère un nouveau chemin aleatoire qui conserve le debut et la fin"""
    new_path = [path[0]]

    for i in range(1, len(path)-1):
        x, y = path[i]

        new_x = randint(max(0, x-spread), min(map.NB_LONG_NAVIGABLE-1, x+spread))
        new_y = randint(max(0, y-spread), min(map.NB_LAT_NAVIGABLE-1, y+spread))
        while (map.navigable[new_y][new_x] != 1
               or (new_x, new_y) in new_path
               or (new_x, new_y) == path[-1]):
            new_x = randint(max(0, x-spread), min(map.NB_LONG_NAVIGABLE-1, x+spread))
            new_y = randint(max(0, y-spread), min(map.NB_LAT_NAVIGABLE-1, y+spread))
        
        new_path.append((new_x, new_y))
    
    new_path.append(path[-1])
    return new_path

def gen_init_pop(map, pol, path, spread, size):
    """Genère une population de size chemins valides"""
    pop = []
    scores = []
    while len(pop) != size:
        indiv = gen_random_path(map, path, spread)
        score = evaluate(map, pol, indiv)
        if score == SCORE_INF:
            continue
        pop.append(indiv)
        scores.append(score)
    return sort_pop(pop, scores)

### operation de cross-over
def cross_over(path1, path2):
    """Cross over non deterministe optimisé"""
    length1 = len(path1)
    length2 = len(path2)
    nb_couples = int(0.10*length1*length2)
    indices = [(randrange(length1), randrange(length2)) for i in range(nb_couples)]
    idx = np.argmin([distance_euclidienne(path1[i], path2[j]) for (i, j) in indices])
    i_merge, j_merge = indices[idx]

    # on enlève potentiellement le point de jointure s'il est exactement le même
    if path1[i_merge] == path2[j_merge]:
        return path1[:i_merge]+path2[j_merge:]
    return path1[:i_merge+1]+path2[j_merge:]

### operations de mutations
def mut_add(map, path):
    """Ajoute un point au milieu de deux points plutôt eloignes"""
    delta = [(i, map.distance_ortho(path[i+1][0], path[i+1][1], path[i][0], path[i][1]))
             for i in range(len(path)-1)]
    delta.sort(reverse=True, key=lambda t:t[1])
    
    idx_insert = delta[np.random.choice(list(range(len(delta))),
                                        p=distribution(len(delta), sp=2))][0]
    x_prev, y_prev = path[idx_insert]
    x_next, y_next = path[idx_insert+1]
    new_point = (int((x_prev+x_next)/2), int((y_prev+y_next)/2))
    while (map.navigable[new_point[1]][new_point[0]] != 1):
        idx_insert = delta[np.random.choice(list(range(len(delta))),
                                            p=distribution(len(delta), sp=2))][0]
        x_prev, y_prev = path[idx_insert]
        x_next, y_next = path[idx_insert+1]
        new_point = (int((x_prev+x_next)/2), int((y_prev+y_next)/2))

    new_path = path.copy()
    new_path.insert(idx_insert+1, new_point)
    
    return new_path

def mut_del(map, path):
    """Supprime un point aleatoirement (sauf debut et fin)"""
    idx = randrange(1, len(path)-1)
    new_path = path.copy()
    new_path.pop(idx)

    return new_path

def mut_angle(map, path):
    """Supprime le point qui forme le plus grand angle du chemin"""
    new_path = path.copy()
    angle_min = 180
    idx = -1

    for i in range(len(path)-2):
        angle = angle_entre_points(path[i], path[i+1], path[i+2])*180/np.pi
        if angle < angle_min:
            idx = i+1
            angle_min = angle
    
    new_path.pop(idx)
    return new_path
    
def mut_edit(map, path, spread=8):
    """Modifie aleatoirement les coordonnees d'un point du chemin"""
    new_path = path.copy()
    
    idx = randrange(1, len(path)-1)
    x, y = path[idx]
    new_x = randint(max(0, x-spread), min(map.NB_LONG_NAVIGABLE-1, x+spread))
    new_y = randint(max(0, y-spread), min(map.NB_LAT_NAVIGABLE-1, y+spread))
    while (map.navigable[new_y][new_x] != 1):
        idx = randrange(1, len(path)-1)
        x, y = path[idx]
        new_x = randint(max(0, x-spread), min(map.NB_LONG_NAVIGABLE-1, x+spread))
        new_y = randint(max(0, y-spread), min(map.NB_LAT_NAVIGABLE-1, y+spread))
    
    new_path[idx] = (new_x, new_y)
    return new_path

def repair(map, path, res):
    """Permet de rajouter des points au chemin si sa resolution n'est pas assez precise"""
    new_path = path.copy()
    j = 0
    for i in range(len(path)-1):
        if distance_manhattan(new_path[j], new_path[j+1]) > res:
            raccordement = gen_path_discret(map, new_path[j][0], new_path[j][1],
                                            new_path[j+1][0], new_path[j+1][1], res)
            new_path[j:j+2] = raccordement
            j += len(raccordement)-2
        else:
            j += 1
    
    return new_path

### execution de l'algorithme
def iteration(map, pol, pop, scores, param):
    """Calcule une iteration et renvoie la population triee"""
    nb_indiv = len(pop)
    nb_elite_selection = int(nb_indiv*param["elite-selection"])
    nb_quadratic_selection = int(nb_indiv*param["quadratic-selection"])

    new_pop = pop[:nb_elite_selection]
    new_scores = scores[:nb_elite_selection]
    idxs_selected = np.random.choice(list(range(nb_elite_selection, nb_indiv)),
                                     nb_quadratic_selection,
                                     replace=False,
                                     p=distribution(nb_indiv-nb_elite_selection))
    for i in idxs_selected:
        new_pop.append(pop[i])
        new_scores.append(scores[i])
    
    while len(new_pop) != nb_indiv:
        i, j = np.random.choice(list(range(nb_elite_selection+nb_quadratic_selection)),
                                2,
                                replace=False)
        
        try:
            new_indiv = repair(map, cross_over(pop[i], pop[j]), param["resolution"])
        except:
            continue

        new_pop.append(new_indiv)
    
    for i in np.random.choice(list(range(len(new_pop))), int(nb_indiv*param["freq-add"])):
        new_pop[i] = mut_add(map, new_pop[i])
    for i in np.random.choice(list(range(len(new_pop))), int(nb_indiv*param["freq-edit"])):
        try:
            new_pop[i] = repair(map, mut_edit(map, new_pop[i], param["spread-edit"]),
                                param["resolution"])
        except:
            pass
    for i in np.random.choice(list(range(len(new_pop))), int(nb_indiv*param["freq-angle"])):
        try:
            new_pop[i] = repair(map, mut_angle(map, new_pop[i]), param["resolution"])
        except:
            pass
    for i in np.random.choice(list(range(len(new_pop))), int(nb_indiv*param["freq-del"])):
        try:
            new_pop[i] = repair(map, mut_del(map, new_pop[i]), param["resolution"])
        except:
            pass

    new_scores = [evaluate(map, pol, indiv) for indiv in new_pop]
    
    return sort_pop(new_pop, new_scores)

def run(map, pol, x_start, y_start, x_end, y_end, param):
    """Algorithme genetique"""
    p = param.copy() # copie des paramètres
    print(f"Sz {p['size']} pour {param['nb-iter']} iterations (add : {round(param['freq-add']*100, 1)}% del : {round(param['freq-del']*100, 1)}% edit : {round(param['freq-edit']*100, 1)}% angle : {round(param['freq-angle']*100, 1)}%)")
    start_time = time.time()

    # population initiale
    path = gen_path_discret(map, x_start, y_start, x_end, y_end, p["resolution"])
    pop, scores = gen_init_pop(map, pol, path, p["init-spread"], p["size"])
    best_indiv = [pop[0]]
    best_score = [scores[0]]
    i = 0

    while i < p["nb-iter"]:
        i += 1

        if i==100: # on augmente la frequence des mutations à partir de la 100e iteration
            p["freq-add"] *= 3
            p["freq-edit"] *= 3
            p["freq-angle"] *= 3
            p["freq-del"] *= 3

        pop, scores = iteration(map, pol, pop, scores, p)
        best_indiv.append(pop[0])
        best_score.append(scores[0])
        
        print(f"Iteration : {i} {scores[:10]} (unique : {len(set(scores))})")

    print(f"Temps d'execution : {round(time.time()-start_time)}s")
    
    return best_indiv[-1], best_score[-1], best_score