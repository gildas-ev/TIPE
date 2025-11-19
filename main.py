import sys
sys.setrecursionlimit(10000)

from tools import *
from polaire import *
from map import *
from GA import *

pol = Polaire("data/pogo40.txt")
pol.show()

# map = Map("data/era5_trans.grib", "data/gebco_trans.nc", facteur=75, offset=14)
map = Map("data/era5_bzh.grib", "data/gebco_bzh.nc", facteur=4, offset=0)
# map = Map("data/era5_rdr2022.grib", "data/gebco_trans.nc", facteur=50, offset=8*24+14)
# map = Map("data/era5_rdr2006.grib", "data/gebco_trans.nc", facteur=50, offset=28*24+13)
map.show_nav()
map.show_dataset()

x_brest, y_brest = map.closest_coord(-4.665, 48.312)
x_lorient, y_lorient = map.closest_coord(-3.629168, 47.707465)
# x_cadix, y_cadix = map.closest_coord(-6.370237, 36.462851)
# x_stmalo, y_stmalo = map.closest_coord(-2.087813, 48.737522)
# x_guadeloupe, y_guadeloupe = map.closest_coord(-60.864250, 16.589677)

travel_time, prev = map.dijkstra(pol, (x_lorient, y_lorient), (x_brest, y_brest))
path = retrive_path(prev, (x_lorient, y_lorient), (x_brest, y_brest))
print(f"Temps de trajet : {np.round(travel_time[y_brest][x_brest]/3600, 2)}h  ({np.round(travel_time[y_brest][x_brest]/3600/24, 1)}j)")
map.show_path(path)
map.show_isochrones(travel_time)

travel_time, prev = map.astar(pol, (x_lorient, y_lorient), (x_brest, y_brest), 1.5)
path = retrive_path(prev, (x_lorient, y_lorient), (x_brest, y_brest))
print(f"Temps de trajet : {np.round(travel_time[y_brest][x_brest]/3600, 2)}h  ({np.round(travel_time[y_brest][x_brest]/3600/24, 1)}j)")
map.show_path(path)
map.show_isochrones(travel_time)

param = {
   "size":100,
   "nb-iter":200,
   "init-spread":8,
   "elite-selection":0.1,
   "quadratic-selection":0.2,
   "freq-add":0.015,
   "freq-edit":0.035,
   "spread-edit":5,
   "freq-angle":0.035,
   "freq-del":0.015,
   "resolution":4,
}

path, score, best_score = run(map, pol, x_lorient, y_lorient, x_brest, y_brest, param)
map.show_path_folium(path, f"{score}")
map.show_path(path)
plt.plot([t/3600 for t in best_score])
plt.xlabel("Nb itérations")
plt.ylabel("Temps (h)")
plt.ylim(0)
plt.show()

# TESTS TAILLE POP
# scores = []
# for sz in [50, 75, 100, 125, 150]:
#    print(f"Size {sz}")
#    param["size"] = sz
#    score_current = []
#    for i in range(6):
#       path, score, best_score = run(map, pol, x_lorient, y_lorient, x_brest, y_brest, param)
#       score_current.append(score/3600)
#       print(f"Score {score/3600}h")
#    scores.append(score_current)
# plt.boxplot(scores)
# plt.ylim(0)
# plt.show()