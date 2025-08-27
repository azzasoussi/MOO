from deap import base, creator, tools

# Création de FitnessMin à 3 objectifs
creator.create('FitnessMin', base.Fitness, weights=(-1.0, -1.0, -1.0))
creator.create('Individual', list, fitness=creator.FitnessMin)

# Création manuelle d'une petite population avec des fitness variés
pop = []

ind0 = creator.Individual([0])  # Excellent
ind0.fitness.values = (1.0, 2.0, 3.0)
pop.append(ind0)

ind1 = creator.Individual([1])  # Dominé par ind0
ind1.fitness.values = (2.0, 3.0, 4.0)
pop.append(ind1)

ind2 = creator.Individual([2])  # Meilleur sur Z1 mais pire ailleurs
ind2.fitness.values = (0.5, 5.0, 6.0)
pop.append(ind2)

ind3 = creator.Individual([3])  # Identique à ind0
ind3.fitness.values = (1.0, 2.0, 3.0)
pop.append(ind3)

# Sélection avec NSGA-2 (full pop)
selected = tools.selNSGA2(pop, len(pop))

# Affichage des résultats avec front rank et crowding distance
print("Résultats de tools.selNSGA2 avec rang de front et crowding :\n")
for i, ind in enumerate(selected):
    print(f"Individu {i}: {ind}")
    print(f"  Fitness           : {ind.fitness.values}")
    print(f"  Front Rank        : {getattr(ind.fitness, 'rank', 'N/A')}")
    print(f"  Crowding Distance : {getattr(ind.fitness, 'crowding_dist', 'N/A')}")
    print()