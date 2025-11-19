import time
from heapq import *

import numpy as np
import xarray as xr
import netCDF4 as nc
import folium

import matplotlib.pyplot as plt
from matplotlib.ticker import IndexLocator
from matplotlib import animation

from tools import *

# directions (du, dv) du cadran sud-est
dir_quarter = [(1, 0), (3, 1), (2, 1), (3, 2), (1, 1), (2, 3), (1, 2), (1, 3)]
dir_check = [[(1, 0)], [(3, 1), (1, 0), (2, 1)], [(2, 1), (1, 0)], [(3, 2), (1, 1), (2, 1)],
             [(1, 1)], [(2, 3), (1, 1), (1, 2)], [(1, 2), (0, 1)], [(1, 3), (0, 1), (1, 2)]]

directions = []
directions_check = []

# ajoute les autres cadrans par rotation
for i in range(len(dir_quarter)):
   du, dv = dir_quarter[i]
   directions.append((du, dv))
   directions_check.append([(d[0], d[1]) for d in dir_check[i]])
   
   directions.append((-du, dv))
   directions_check.append([(-d[0], d[1]) for d in dir_check[i]])
   
   directions.append((-du, -dv))
   directions_check.append([(-d[0], -d[1]) for d in dir_check[i]])
   
   directions.append((du, -dv))
   directions_check.append([(d[0], -d[1]) for d in dir_check[i]])

class Map:
   """Gestion des grilles de données"""

   def __init__(self, weather_path, gebco_path, facteur=1, offset=0):
      """Charge les données météorologiques et bathymétriques.
      Ces dernières sont réduites du facteur souhaité"""
      load = xr.open_dataset(weather_path, engine="cfgrib")
      total_time = np.shape(load["u10"].data)[0]
      load = load.tail(total_time-offset)

      self.TIMELINE = total_time-offset
      self.dataset = load
      self.dataset.load()
      self.dataset_u10 = [load["u10"].data[hour].copy() for hour in range(self.TIMELINE)]
      self.dataset_v10 = [load["v10"].data[hour].copy() for hour in range(self.TIMELINE)]
      
      self.LONG_MIN = self.dataset.coords["longitude"].data[0]
      self.LONG_MAX = self.dataset.coords["longitude"].data[-1]
      self.LAT_MIN = self.dataset.coords["latitude"].data[-1]
      self.LAT_MAX = self.dataset.coords["latitude"].data[0]
      self.NB_LONG_ERA5 = np.shape(self.dataset.coords["longitude"].data)[0]
      self.NB_LAT_ERA5 = np.shape(self.dataset.coords["latitude"].data)[0]

      print("Long/lat range :", self.LONG_MIN, self.LONG_MAX, self.LAT_MIN, self.LAT_MAX)

      depth = np.flipud(nc.Dataset(gebco_path)["elevation"])
      self.FACTEUR = facteur
      self.NAV_CELLSIZE = facteur*0.004166666667
      if facteur != 1:
         shape = np.shape(depth)
         shape_shrink = (shape[0]-(shape[0]%facteur), shape[1]-(shape[1]%facteur))
         shape_final = (shape_shrink[0]//facteur, shape_shrink[1]//facteur)
         print("Shape ", shape, shape_shrink, shape_final)
         depth = depth[0:shape_shrink[0], 0:shape_shrink[1]]
         self.navigable = -np.sign(rebin(depth, shape_final))
      else:
         self.navigable = -np.sign(depth)
      self.NB_LONG_NAVIGABLE = np.shape(self.navigable)[1]
      self.NB_LAT_NAVIGABLE = np.shape(self.navigable)[0]
   
   def closest_wind_measure(self, x_NAV, y_NAV):
      """Retourne les coordonnées de la position ERA5 les plus proches de (x_NAV, y_NAV)"""
      x_ERA5 = int(x_NAV*(self.NB_LONG_ERA5-1)/(self.NB_LONG_NAVIGABLE-1)+0.5)
      y_ERA5 = int(y_NAV*(self.NB_LAT_ERA5-1)/(self.NB_LAT_NAVIGABLE-1)+0.5)
      return (x_ERA5, y_ERA5)

   def closest_coord(self, long, lat):
      """Retourne les coordonnées (x_NAV, y_NAV) les plus proches de coordonnées sphériques"""
      x_NAV = int((self.NB_LONG_NAVIGABLE-1)*(long-self.LONG_MIN)/
                  (self.LONG_MAX-self.LONG_MIN)+0.5)
      y_NAV = int((self.NB_LAT_NAVIGABLE-1)*(self.LAT_MAX-lat)/
                  (self.LAT_MAX-self.LAT_MIN)+0.5)

      return (x_NAV, y_NAV)

   def uv_wind(self, x_ERA5, y_ERA5, t):
      """Retourne les composantes UV du vent à l'instant t (secondes)
      à la position (x_ERA5, y_ERA5)"""
      hour = int(np.floor(t/3600))
      if hour >= self.TIMELINE:
         raise Exception("La requête dépasse la plage de temps des données")
      u_wind = self.dataset_u10[hour][y_ERA5][x_ERA5]
      v_wind = self.dataset_v10[hour][y_ERA5][x_ERA5]
      
      return (u_wind, v_wind)

   def wind_speed(self, x_ERA5, y_ERA5, t):
      """Retourne la vitesse du vent (m/s) à l'instant t (s) à la position (x_ERA5, y_ERA5)"""
      uv = self.uv_wind(x_ERA5, y_ERA5, t)
      return norme(uv)

   def angle_attaque(self, x_NAV, y_NAV, t, direction):
      """Retoure l'angle d'attaque (degré) formé par le bateau
      sous une direction à l'instant t (s)"""
      x_ERA5, y_ERA5 = self.closest_wind_measure(x_NAV, y_NAV)
      wind = self.uv_wind(x_ERA5, y_ERA5, t)
      norme_wind = norme(wind)
      norme_direction = norme(direction)
      produit_scalaire = wind[0]*direction[0]+wind[1]*direction[1]
      cos_angle = produit_scalaire/norme_wind/norme_direction
      return np.arccos(cos_angle)*180/np.pi

   def distance_ortho(self, x1_NAV, y1_NAV, x2_NAV, y2_NAV):
      """Calcule la distance orthodromique en mile de (x1_NAV, y1_NAV) à (x2_NAV, y2_NAV)"""
      long1 = (self.LONG_MIN + x1_NAV*self.NAV_CELLSIZE)*np.pi/180
      long2 = (self.LONG_MIN + x2_NAV*self.NAV_CELLSIZE)*np.pi/180
      lat1 = (self.LAT_MAX - y1_NAV*self.NAV_CELLSIZE)*np.pi/180
      lat2 = (self.LAT_MAX - y2_NAV*self.NAV_CELLSIZE)*np.pi/180

      deg = 180/np.pi*np.arccos(np.sin(lat1)*np.sin(lat2) + 
                                np.cos(lat1)*np.cos(lat2)*np.cos(long2-long1))

      return 60*deg
   
   def show_nav(self):
      """Affiche le plan navigable"""
      fig, ax = plt.subplots(1, 1)
      img = np.full(shape=(self.NB_LAT_NAVIGABLE, self.NB_LONG_NAVIGABLE, 3),
                    fill_value=(0, 0, 0))
      for y in range(self.NB_LAT_NAVIGABLE):
         for x in range(self.NB_LONG_NAVIGABLE):
            if self.navigable[y][x] == 1:
               img[y][x] = [176,222,237]
            else:
               img[y][x] = [245,219,184]
      ax.imshow(img, extent=[self.LONG_MIN, self.LONG_MAX, self.LAT_MIN, self.LAT_MAX])
      # ax.xaxis.set_major_locator(IndexLocator(base=.25, offset=0))
      # ax.yaxis.set_major_locator(IndexLocator(base=.25, offset=0))
      plt.legend()
      plt.grid(which="major")
      plt.show()

   def show_dataset(self, time_interval=200):
      """Animation des données du vent sur fond de carte"""
      fig, ax = plt.subplots(1, 1)
      img = np.full(shape=(self.NB_LAT_NAVIGABLE, self.NB_LONG_NAVIGABLE, 3),
                    fill_value=(0, 0, 0))
      for y in range(self.NB_LAT_NAVIGABLE):
         for x in range(self.NB_LONG_NAVIGABLE):
            if self.navigable[y][x] == 1:
               img[y][x] = [176,222,237]
            else:
               img[y][x] = [245,219,184]
      ax.imshow(img, extent=[self.LONG_MIN, self.LONG_MAX, self.LAT_MIN, self.LAT_MAX])
      # ax.xaxis.set_major_locator(IndexLocator(base=.25, offset=0.125))
      # ax.yaxis.set_major_locator(IndexLocator(base=.25, offset=0.125))
      plt.grid(which="major")

      X, Y = np.meshgrid(self.dataset.coords["longitude"].data,
                         self.dataset.coords["latitude"].data)
      qr = ax.quiver(X, Y, self.dataset["u10"].data[0], self.dataset["v10"].data[0])
      
      def update(i):
         qr.set_UVC(self.dataset["u10"].data[i], self.dataset["v10"].data[i])
         plt.savefig(f"dataset_{i}.png")
         return qr
      
      anim = animation.FuncAnimation(fig,
                                     update,
                                     interval=time_interval,
                                     frames=self.TIMELINE,
                                     repeat=False)
      # anim.save(filename="dataset", writer="imagemagick")
      plt.show()

   def show_path(self, path):
      """Affiche un chemin sur le plan navigable"""
      fig, ax = plt.subplots(1, 1)
      img = np.full(shape=(self.NB_LAT_NAVIGABLE, self.NB_LONG_NAVIGABLE, 3),
                    fill_value=(0, 0, 0))
      for y in range(self.NB_LAT_NAVIGABLE):
         for x in range(self.NB_LONG_NAVIGABLE):
            if self.navigable[y][x] == 1:
               img[y][x] = [176,222,237]
            else:
               img[y][x] = [245,219,184]

      for x, y in path:
         img[y][x] = [153, 0, 0]
      ax.imshow(img, extent=[self.LONG_MIN, self.LONG_MAX, self.LAT_MIN, self.LAT_MAX])
      # ax.xaxis.set_major_locator(IndexLocator(base=.25, offset=0))
      # ax.yaxis.set_major_locator(IndexLocator(base=.25, offset=0))
      plt.grid(which="major")
      plt.show()

   def show_path_3D(self, path, travel_time):
      """Affiche un chemin en 3D projeté sur le plan navigable"""
      fig = plt.figure(1)
      ax = fig.add_subplot(projection='3d')
      X, Y = np.meshgrid(np.linspace(self.LONG_MIN, self.LONG_MAX, self.NB_LAT_NAVIGABLE),
                         np.linspace(self.LAT_MAX, self.LAT_MIN, self.NB_LAT_NAVIGABLE))
      Z = np.zeros(shape=X.shape)
      
      img = np.full(shape=(self.NB_LAT_NAVIGABLE, self.NB_LONG_NAVIGABLE, 3),
                    fill_value=(0, 0, 0))
      for y in range(self.NB_LAT_NAVIGABLE):
         for x in range(self.NB_LONG_NAVIGABLE):
            if self.navigable[y][x] == 1:
               img[y][x] = [176,222,237]
            else:
               img[y][x] = [245,219,184]

      x_path = []
      y_path = []
      z_time = []
      for x, y in path:
         img[y][x] = [153, 0, 0]
         
         x_long = self.LONG_MIN + x*self.NAV_CELLSIZE
         y_lat = self.LAT_MAX - y*self.NAV_CELLSIZE
         x_path.append(x_long)
         y_path.append(y_lat)
         z_time.append(travel_time[y][x]/3600)
      
      ax.plot(x_path, y_path, z_time, '.', zorder=10, c='red',markersize=2)
      ax.plot_surface(X, Y, Z, facecolors=img/255, antialiased=True, rasterized=False)
      plt.show()

   def show_path_folium(self, path, name=""):
      """Affiche un chemin sur une carte interactive"""
      longitudes = [self.LONG_MIN + pt[0]*self.NAV_CELLSIZE for pt in path]
      latitudes = [self.LAT_MAX - pt[1]*self.NAV_CELLSIZE for pt in path]
      carte = folium.Map(location=[latitudes[0], longitudes[0]], zoom_start=10)

      chemin = folium.PolyLine(locations=list(zip(latitudes, longitudes)), color='blue')
      carte.add_child(chemin)

      if name == "":
         carte.save(f'{time.time()}.html')
      else:
         carte.save(f'{name}.html')

   def show_isochrones(self, travel_time):
      """Affiche les isochrones jusqu'au temps time"""
      fig, ax = plt.subplots(1, 1)
      img = np.full(shape=(self.NB_LAT_NAVIGABLE, self.NB_LONG_NAVIGABLE, 3),
                    fill_value=(0, 0, 0))
      
      t_max = int(np.floor(np.max(travel_time)/3600))
      if t_max == 0:
         raise Exception("Temps pas assez long")
      
      for y in range(self.NB_LAT_NAVIGABLE):
         for x in range(self.NB_LONG_NAVIGABLE):
            dt = travel_time[y][x]
            if self.navigable[y][x] == -1:
               img[y][x] = [245,219,184]
            elif dt == -1:
               img[y][x] = [176,222,237]
            else:
               dt = int(np.floor(dt/3600))
               img[y][x] = [60+int((255-60)*dt/t_max), 255+int((154-255)*dt/t_max), 0]
      ax.imshow(img, extent=[self.LONG_MIN, self.LONG_MAX, self.LAT_MIN, self.LAT_MAX])
      # ax.xaxis.set_major_locator(IndexLocator(base=.25, offset=0))
      # ax.yaxis.set_major_locator(IndexLocator(base=.25, offset=0))
      plt.grid(which="major")
      plt.show()

   def show_isochrones_3D(self, travel_time):
      """Affiche les isochrones en surface"""
      fig = plt.figure(1)
      ax = fig.add_subplot(projection='3d')
      X, Y = np.meshgrid(np.linspace(self.LONG_MIN, self.LONG_MAX, self.NB_LONG_NAVIGABLE),
                         np.linspace(self.LAT_MAX, self.LAT_MIN, self.NB_LAT_NAVIGABLE))
      
      Z_map = np.zeros(shape=X.shape)
      Z_time = np.copy(travel_time).astype(np.float32)
      Z_time[Z_time==-1]=np.nan
      Z_time = Z_time/3600
      
      img = np.full(shape=(self.NB_LAT_NAVIGABLE, self.NB_LONG_NAVIGABLE, 3),
                    fill_value=(0, 0, 0))
      for y in range(self.NB_LAT_NAVIGABLE):
         for x in range(self.NB_LONG_NAVIGABLE):
            if self.navigable[y][x] == 1:
               img[y][x] = [176,222,237]
            else:
               img[y][x] = [245,219,184]

      jet = plt.get_cmap('jet')
      ax.plot_surface(X, Y, Z_time, alpha=0.5, rstride = 1, cstride = 1,
                      cmap = jet, linewidth = 0)
      ax.plot_surface(X, Y, Z_map, facecolors=img/255)
      
      plt.show()
   
   def dijkstra(self, pol, start, end):
      """Algorithme de Dijkstra"""
      start_time = time.time()

      if self.navigable[start[1]][start[0]] == -1:
         raise Exception("Voie non navigable (depart)")
      if self.navigable[end[1]][end[0]] == -1:
         raise Exception("Voie non navigable (fin)")

      shape_navigable = np.shape(self.navigable)
      shape_prev = (shape_navigable[0], shape_navigable[1], 2)

      visited = np.zeros(shape=shape_navigable)
      travel_time = np.full(shape=shape_navigable, fill_value=self.TIMELINE*3600*100)
      prev = np.full(shape=shape_prev, fill_value=(0, 0))

      visited[start[1]][start[0]] = 1
      travel_time[start[1]][start[0]] = 0

      # pq contient des éléments (t, x_NAV y_NAV)
      pq = []
      heappush(pq, (0, start[0], start[1]))

      while len(pq)!=0 and not visited[end[1]][end[0]]:
         t, x_NAV, y_NAV = heappop(pq)
         visited[y_NAV][x_NAV] = 1

         for i in range(len(directions)):
            d = directions[i]
            du, dv = d
            
            # on vérifie que le noeud voisin est accessible et navigable
            if (x_NAV+du<0 or
                x_NAV+du>=shape_navigable[1] or
                y_NAV+dv<0 or
                y_NAV+dv>=shape_navigable[0]):
               continue
            accessible = True
            
            # on vérfie qu'il n'y a pas une case non navigable sur le chemin
            for dir_check in directions_check[i]: 
               if self.navigable[y_NAV+dir_check[1]][x_NAV+dir_check[0]] == -1:
                  accessible = False
                  break
            if not accessible:
               continue

            # on calcule le temps de trajet au voisin à l'instant t
            x_ERA5, y_ERA5 = self.closest_wind_measure(x_NAV, y_NAV)
            distance = self.distance_ortho(x_NAV, y_NAV, x_NAV+du, y_NAV+dv) # en mile
            w_speed = self.wind_speed(x_ERA5, y_ERA5, t)*1.944 # conversion m/s en kn
            angle = self.angle_attaque(x_NAV, y_NAV, t, d)
            vitesse = pol.speed(w_speed, angle) # en kn (mile/h)

            if vitesse == 0:
               continue

            dt = int(np.round(distance/vitesse*3600))

            if t+dt < travel_time[y_NAV+dv][x_NAV+du]:
               travel_time[y_NAV+dv][x_NAV+du] = t+dt
               prev[y_NAV+dv][x_NAV+du] = d
               heappush(pq, (t+dt, x_NAV+du, y_NAV+dv))

      for x in range(self.NB_LONG_NAVIGABLE):
         for y in range(self.NB_LAT_NAVIGABLE):
            if travel_time[y][x] == 3600*100*self.TIMELINE:
               travel_time[y][x] = -1

      print(f"Temps d'execution : {round(time.time()-start_time)}s")
      return travel_time, prev
   
   def astar(self, pol, start, end, alpha=1):
      """Algorithme de Dijkstra"""
      start_time = time.time()

      if self.navigable[start[1]][start[0]] == -1:
         raise Exception("Voie non navigable (depart)")
      if self.navigable[end[1]][end[0]] == -1:
         raise Exception("Voie non navigable (fin)")

      shape_navigable = np.shape(self.navigable)
      shape_prev = (shape_navigable[0], shape_navigable[1], 2)

      visited = np.zeros(shape=shape_navigable)
      travel_time = np.full(shape=shape_navigable, fill_value=self.TIMELINE*3600*100)
      prev = np.full(shape=shape_prev, fill_value=(0, 0))

      visited[start[1]][start[0]] = 1
      travel_time[start[1]][start[0]] = 0

      def heuristique(x_NAV, y_NAV):
            return alpha*self.distance_ortho(x_NAV, y_NAV, end[0], end[1])/pol.max_speed*3600

      # pq contient des éléments (t+heuristique, t, x_NAV y_NAV)
      pq = []
      heappush(pq, (heuristique(start[0], start[1]), 0, start[0], start[1]))

      while len(pq)!=0 and not visited[end[1]][end[0]]:
         cost, t, x_NAV, y_NAV = heappop(pq)
         visited[y_NAV][x_NAV] = 1

         for i in range(len(directions)):
            d = directions[i]
            du, dv = d
            
            # on vérifie que le noeud voisin est accessible et navigable
            if (x_NAV+du<0 or
                x_NAV+du>=shape_navigable[1] or
                y_NAV+dv<0 or
                y_NAV+dv>=shape_navigable[0]):
               continue
            accessible = True
            
            # on vérfie qu'il n'y a pas une case non navigable sur le chemin
            for dir_check in directions_check[i]: 
               if self.navigable[y_NAV+dir_check[1]][x_NAV+dir_check[0]] == -1:
                  accessible = False
                  break
            if not accessible:
               continue

            # on calcule le temps de trajet au voisin à l'instant t
            x_ERA5, y_ERA5 = self.closest_wind_measure(x_NAV, y_NAV)
            distance = self.distance_ortho(x_NAV, y_NAV, x_NAV+du, y_NAV+dv) # en mile
            w_speed = self.wind_speed(x_ERA5, y_ERA5, t)*1.944 # conversion m/s en kn
            angle = self.angle_attaque(x_NAV, y_NAV, t, d)
            vitesse = pol.speed(w_speed, angle) # en kn (mile/h)

            if vitesse == 0:
               continue

            dt = int(np.round(distance/vitesse*3600))

            if t+dt < travel_time[y_NAV+dv][x_NAV+du]:
               travel_time[y_NAV+dv][x_NAV+du] = t+dt
               prev[y_NAV+dv][x_NAV+du] = d
               heappush(pq, (t+dt+heuristique(x_NAV+du, y_NAV+dv), t+dt, x_NAV+du, y_NAV+dv))

      for x in range(self.NB_LONG_NAVIGABLE):
         for y in range(self.NB_LAT_NAVIGABLE):
            if travel_time[y][x] == 3600*100*self.TIMELINE:
               travel_time[y][x] = -1

      print(f"Temps d'execution : {round(time.time()-start_time)}s")
      return travel_time, prev