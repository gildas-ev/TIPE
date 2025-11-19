import numpy as np
import matplotlib
import matplotlib.pyplot as plt

class Polaire:
    """Polaire de vitesse"""

    def __init__(self, file_path, nb_speeds=9):
        self.pol = {} # (Angle deg, vitesse vent kn) -> vitesse bateau kn
        self.file_path = file_path
        with open(file_path) as f:
            self.tws = list(map(int, f.readline().split("\t")[1:]))  
            self.tws = self.tws[:nb_speeds]
            self.twa = []

            for line in f.readlines(): # lecture des donnees ligne par ligne
                line = list(map(float, line.split("\t")))
                self.twa.append(line[0])
                for i in range(nb_speeds):
                    self.pol[line[0], self.tws[i]] = line[i+1]
            
            self.tws = np.array(self.tws) # liste des vitesses des vents enregistres
            self.twa = np.array(self.twa) # listes des angles enregistres
            # vitese maximale sous toute condition (pour l'heuristique)
            self.max_speed = max([max([self.pol[angle, w_speed] for w_speed in self.tws])
                                  for angle in self.twa])

    def speed(self, w_speed, angle):
        """Retourne la vitesse la plus proche donnee par la polaire
        pour une vitesse de vent (kn) et un angle quelconque"""
        w_speed = self.tws[np.abs(self.tws-w_speed).argmin()]
        angle = self.twa[np.abs(self.twa-angle).argmin()]
        return self.pol[angle, w_speed]

    def show(self):
        """Affiche le diagramme de vitesse"""
        fig, ax = plt.subplots(subplot_kw={'projection': 'polar'})
        ax.set_theta_zero_location("N")
        colors = matplotlib.cm.jet(np.linspace(0, 0.8, self.tws.size))

        for i, wind_speed in enumerate(self.tws):
            ax.plot(np.deg2rad(self.twa),
                    [self.pol[angle, wind_speed] for angle in self.twa],
                    label=str(wind_speed),
                    color = colors[i])
        
        ax.set_title(f"Polaire de vitesse (kn) \n{self.file_path}")
        plt.legend()
        plt.show()