import random
import numpy as np
from deap import base, creator, tools
from typing import List, Tuple
from utils import load_instance, spread_delta_prime
import matplotlib.pyplot as plt
import os
from classes import Client  
from nsga_vrp.clustering import run_clustering, plot_cluster_list
from iterated_local_search import ils
from deap.tools.emo import assignCrowdingDist
from nsga_vrp.combination import Solution, tree_based_combination_with_pruning
import time
from pymoo.indicators.hv import HV
import csv
from vns import vns
import math


class NSGA2VRP:
    def __init__(self, clients:list[Client],
                depot:Client, distance_matrix,
                pop_size:int,
                cx_prob:float,
                mut_prob:float,
                num_gen:int,
                ind_size: int):
        self.depot = depot
        self.clients = clients
        self.distance_matrix = distance_matrix
        self.setup_parameters(pop_size, cx_prob, mut_prob, num_gen, ind_size)
        self.setup_deap()
        
    def setup_parameters(self, pop_size:int, cx_prob:float, mut_prob:float, num_gen:int, ind_size:int):
        self.pop_size = pop_size #1000
        self.cx_prob = cx_prob #0.9
        self.mut_prob = mut_prob #0.01
        self.num_gen = num_gen #1000
        self.ind_size = ind_size
        
    def setup_deap(self):
        # Fitness and individual creation
        creator.create('FitnessMin', base.Fitness, weights=(-1.0, -1.0))
        creator.create('Individual', list, fitness=creator.FitnessMin)

        # Toolbox configuration
        self.toolbox = base.Toolbox()
        indices = [c.id for c in self.clients]
        
        # Genetic operators
        self.toolbox.register('indices', random.sample, indices, self.ind_size)
        self.toolbox.register('individual', tools.initIterate, creator.Individual, self.toolbox.indices)
        self.toolbox.register('population', tools.initRepeat, list, self.toolbox.individual)
        
        # Evaluation and selection
        self.toolbox.register('evaluate', self.evaluate_individual)
        #self.toolbox.register('select', tools.selNSGA2)
        self.toolbox.register('select', tools.selNSGA2)
        
        # Crossover and mutation
        self.toolbox.register('mate', self.cxOrderedVrp)
        self.toolbox.register('mutate', self.mutationShuffle, indpb=0.1)
        
        # Statistics
        self.stats = tools.Statistics(lambda ind: ind.fitness.values)
        self.stats.register('avg', np.mean, axis=0)
        self.stats.register('min', np.min, axis=0)
        self.stats.register('max', np.max, axis=0)
        
    def evaluate_individual(self, individual: List[Client]) -> Tuple[float, float, float]:
        #time_violations = self.calculate_time_violations(individual)
        goods_damage = self.calculate_goods_damage_cost(individual)
        co2_emission = self.calculate_co2_emission_cost(individual)
        #return (time_violations, goods_damage, co2_emission)
        return (goods_damage, co2_emission)

    ##### OBJECTIVES #####
    def calculate_time_violations(self, route: List[Client], speed: float = 1.0) -> float:
        total_violations = 0
        current_time = self.depot.ready_time
        last_location = 0  # Depot
            
        for client_id in route:
            client = next(c for c in self.clients if str(c.id) == str(client_id))
            distance = self.distance_matrix[last_location][int(client_id)]
            travel_time = distance / speed
            current_time += travel_time
                
            # Early arrival violation
            if current_time < client.ready_time:
                total_violations += client.ready_time - current_time
                current_time = client.ready_time
                
            # Late arrival violation
            if current_time > client.due_time:
                total_violations += current_time - client.due_time
                
            # Add service time
            current_time += client.service_time
            last_location = int(client.id)
                
        return total_violations
    
    def calculate_goods_damage_cost(self, route: List[Client], phi=0.01, theta=1.0) -> float:
        """Minimize goods spoilage based on arrival times and exponential freshness decay."""
        total_damage_cost = 0.0
        current_time = self.depot.ready_time
        last_location = 0
        for client_id in route:
            client = next(c for c in self.clients if str(c.id) == str(client_id))
            travel_time = self.distance_matrix[last_location][int(client_id)]
            current_time += travel_time
            freshness = np.exp(-phi * (current_time - self.depot.ready_time))  # r(tik) = exp(-φ(tik - tstart))
            damage = client.demand * (1 - freshness)
            total_damage_cost += theta * damage
            current_time = max(current_time, client.ready_time) + client.service_time
            last_location = int(client_id)
        return total_damage_cost
    
    def calculate_co2_emission_cost(self, route: List[Client], efCO2=1.0, ek=1.0, ak=0.05) -> float:
        """Estimate CO2 emissions as a function of load and distance."""
        total_emission = 0.0
        last_location = 0
        current_load = sum(c.demand for c in self.clients)
        for client_id in route:
            client = next(c for c in self.clients if str(c.id) == str(client_id))
            distance = self.distance_matrix[last_location][int(client.id)]
            emission = distance * efCO2 * (ek + ak * current_load)
            total_emission += emission
            current_load -= client.demand
            last_location = int(client.id)
        # Return to depot
        distance = self.distance_matrix[last_location][0]
        total_emission += distance * efCO2 * (ek + ak * current_load)
        return total_emission
    
    ##### OPERATIONS ####
    def mutationShuffle(self, individual: List[int], indpb: float) -> Tuple[List[int]]:
        size = len(individual)
        for i in range(size):
            if random.random() < indpb:
                swap_idx = random.randint(0, size - 2)
                if swap_idx >= i:
                    swap_idx += 1
                individual[i], individual[swap_idx] = individual[swap_idx], individual[i]
        return (individual,)

    def cxOrderedVrp(self, ind1: List[Client], ind2: List[Client]) -> Tuple[List[Client], List[Client]]:
        size = len(ind1)
        a, b = sorted(random.sample(range(size), 2))
        
        def ox_crossover(parent1, parent2):
            child = [None] * size
            # Copy the slice from parent1
            child[a:b+1] = parent1[a:b+1]

            # Fill remaining positions from parent2 in order, skipping already present
            p2_idx = (b + 1) % size
            c_idx = (b + 1) % size
            while None in child:
                if parent2[p2_idx] not in child:
                    child[c_idx] = parent2[p2_idx]
                    c_idx = (c_idx + 1) % size
                p2_idx = (p2_idx + 1) % size
            return child

        new1 = ox_crossover(ind1, ind2)
        new2 = ox_crossover(ind2, ind1)
        
        return creator.Individual(new1), creator.Individual(new2)

    
    def run(self):
        pop = self.toolbox.population(n=self.pop_size)
        
        # Evaluate initial population
        invalid_ind = [ind for ind in pop if not ind.fitness.valid]
        fitnesses = map(self.toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit
            
        # Begin evolution
        pareto_front = []
        for gen in range(self.num_gen):
            pareto_front = tools.ParetoFront()
            #print(f"Generation {gen + 1}/{self.num_gen}")
            
            # Select and clone offspring
            pop = self.toolbox.select(pop, len(pop))
            offspring = tools.selTournamentDCD(pop, len(pop))
            offspring = [self.toolbox.clone(ind) for ind in offspring]
            
            # Apply crossover and mutation
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < self.cx_prob:
                    self.toolbox.mate(child1, child2)
                    del child1.fitness.values, child2.fitness.values
                    
            for mutant in offspring:
                if random.random() < self.mut_prob:
                    self.toolbox.mutate(mutant)
                    del mutant.fitness.values
                    
            # Evaluate invalid individuals
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = map(self.toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
                
            # Select next generation
            pop = self.toolbox.select(pop + offspring, self.pop_size)
            pareto_front.update(pop)

            # Gather and print stats
            record = self.stats.compile(pop)
            #print(f"  Min fitness: {record['min']}")
            
        return pop, pareto_front
    
    
    
    def print_solution(self, individual: List[int]):
        """Print the solution in a readable format"""
        goods_damage_cost, co2_emission_cost = self.evaluate_individual(individual)
        
        print("\nBest Solution Found:")
        #print(f"Total time window violations: {time_violations:.2f}")
        print(f"Total route goods damage cost: {goods_damage_cost:.2f}")
        print(f"Total route CO2 emissions cost: {co2_emission_cost:.2f}")

        route_str = "0 -> " + " -> ".join(map(str, individual)) + " -> 0"
        print(f"Vehicle : {route_str}")

    
    def plot_pareto_front(self, front, title, save_path):
        evaluated = [self.evaluate_individual(ind) for ind in front]
        z1 = [val[0] for val in evaluated]  # Goods damage
        z2 = [val[1] for val in evaluated]  # CO2 emissions
         
        evaluated = [self.evaluate_individual(ind) for ind in front]

        # Sort by distance (objective 2, i.e., evaluated[i][1])
        evaluated.sort(key=lambda tup: tup[1])  # Sort by total_cost

        # Split into two lists
        plt.figure(figsize=(8, 6))
        plt.scatter(z1, z2, color='red')
        plt.plot(z1, z2, color='red', linestyle='-')
        plt.xlabel('Goods damage cost')
        plt.ylabel('CO2 emissions')
        plt.title(title)
        plt.grid()
        plt.savefig(save_path)
        return 
    
def get_top_n_diverse(pareto_front, N):
        assignCrowdingDist(pareto_front)
        sorted_front = sorted(pareto_front, key=lambda ind: ind.fitness.crowding_dist, reverse=True)
        return sorted_front[:N]


def summarize_and_log_time_violations(run_id: int, clusters: list, depot, filename='time_violations_summary_2.csv'):
    total_clients = sum(len(c.clients) for c in clusters)
    total_violation_value = 0
    num_violated_clients = 0
    min_violation = float('inf')
    max_violation = 0

    for cluster in clusters:
        time = depot.ready_time
        prev = depot

        for client in cluster.clients:
            travel = prev.distance_to(client)
            time += travel

            if time < client.ready_time:
                time = client.ready_time

            violation = max(0, time - client.due_time)
            if violation > 0:
                num_violated_clients += 1
                total_violation_value += violation
                min_violation = min(min_violation, violation)
                max_violation = max(max_violation, violation)

            time += client.service_time
            prev = client

    num_clusters = len(clusters)
    avg_violation_per_violated = (
        total_violation_value / num_violated_clients if num_violated_clients else 0
    )
    percent_violated = (num_violated_clients / total_clients) * 100 if total_clients else 0

    if num_violated_clients == 0:
        min_violation = 0  

    # Write to CSV
    with open(filename, mode='a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            run_id,
            num_clusters,
            total_violation_value,
            num_violated_clients,
            avg_violation_per_violated,
            f"{percent_violated:.2f}%",
            min_violation,
            max_violation
        ])

def setup_files_and_dirs(instance_name):
    base_dir = f'./experiments/{instance_name}'
    os.makedirs(base_dir, exist_ok=True)
    
    files = {
        'results_csv': f'{base_dir}/results_summary_{instance_name}.csv',
        'violations_csv': f'{base_dir}/time_violations_{instance_name}.csv',
        'clustering_plot': f'{base_dir}/clustering_{instance_name}.png'
    }
    
    # Initialize CSV files
    with open(files['results_csv'], 'w', newline='') as f:
        csv.writer(f).writerow(['Execution', 'Hypervolume', 'Simulation Time (s)', 'Num Solutions'])
    
    with open(files['violations_csv'], 'w', newline='') as f:
        csv.writer(f).writerow(['run_id', 'cluster_id', 'min_v', 'max_v', 'avg_v'])
    
    return files, base_dir

if __name__ == "__main__":
    # MAIN CONFIG
    instance_names = ["R101", "R102","R201","R202", "C101","C102","C201","C202", "RC101", "RC102", "RC201", "RC202"]
    #Parameters and Constants
    num_runs = 8
    #k = 9  # minimum number of clusters
    T = 5   # minimum size of the pareto set
    ref_point = [2000.0, 9000.0]
    pop_size, cx_prob, mut_prob, num_gen = 200, 0.9, 0.01, 200

    base_dir = f'./experiments/approach2'
    os.makedirs(base_dir, exist_ok=True)
    #prepare results file
    with open(f'{base_dir}/results.csv', 'w', newline='') as f:
        csv.writer(f).writerow(['RunID', 'Instance', 'Num Solutions', 'Time (s)', 'Best_obj1', 'Best_obj2', 'Hypervolume', 'Spread'])

    for instance_name in instance_names:

        instance_path = f'./data/json/{instance_name}.json'
        # Load instance
        instance = load_instance(instance_path)
        depot = Client(0, 0, instance['depot']['coordinates']['x'], instance['depot']['coordinates']['y'], 
                    instance['depot']['ready_time'], instance['depot']['due_time'], instance['depot']['service_time'])
        
        clients = []
        for key, value in instance.items():
            if key.startswith('customer_'):
                clients.append(Client(
                    id=value['id'], x=value['coordinates']['x'], y=value['coordinates']['y'],
                    demand=value['demand'], ready_time=value['ready_time'], 
                    due_time=value['due_time'], service_time=value['service_time']
                ))
    
        distance_matrix = instance['distance_matrix']
        capacity = instance['vehicle_capacity']

        #define the minimum number of clusters
        k = math.ceil(sum(client.demand for client in clients) / capacity) + 1
        
        # Clustering
        clusters = run_clustering(clients, capacity, k)
        plot_cluster_list(clusters, depot, save_path=f'{base_dir}/clustering_plot', 
                        title=f'Clustering Results - {instance_name}')
        
        # Refine clusters
        #new_clusters = ils(clusters, capacity)
        
        # Run experiments
        for run_id in range(num_runs):
            print(f"\n=== Run {run_id} ===")
            start_time = time.time()
            
            # Create execution directory
            """exec_dir = f'{base_dir}/execution_{run_id}'
            os.makedirs(exec_dir, exist_ok=True)"""
            
            
            pareto_fronts = {}
            
            # Process each cluster
            for cluster in clusters:
                print(f'Processing {cluster.id}')
                
                # Run GA
                cluster_clients = cluster.clients 
                ga = NSGA2VRP(cluster_clients, depot, distance_matrix, pop_size, cx_prob, mut_prob, num_gen, len(cluster.clients))
                pop, pareto_front = ga.run()
                
                print(f'Completed {cluster.id} - {len(pareto_front)} solutions')
                
                # Log time violations
                violations = [ga.calculate_time_violations(ind) for ind in pareto_front]
                if violations:
                    min_v, max_v, avg_v = min(violations), max(violations), sum(violations)/len(violations)
                    with open(f'{base_dir}/violations.csv', 'a', newline='') as f:
                        csv.writer(f).writerow([run_id, cluster.id, min_v, max_v, avg_v])
                
                # Select diverse solutions
                selected_pareto_front = get_top_n_diverse(pareto_front, T)
                pf_i = [Solution(route=list(sol), objectives=sol.fitness.values) for sol in selected_pareto_front]
                pareto_fronts[cluster.id] = pf_i
            
            # Combine pareto fronts and calculate metrics
            #global_pareto_front = combine_cluster_pareto_fronts(pareto_fronts)
            
            global_pareto_front = tree_based_combination_with_pruning(pareto_fronts)
            global_pf_array = np.array([sol.objectives for sol in global_pareto_front])

                        #compute HYPERVOLUME
            ideal_point = global_pf_array.min(axis=0)
            nadir_point = global_pf_array.max(axis=0)
            ref_point = nadir_point + 0.1 * (nadir_point - ideal_point)
            hv = HV(ref_point=ref_point)
            hypervolume = hv(global_pf_array)
            hv_max = np.prod(ref_point - ideal_point)
            hv_norm = hypervolume / hv_max if hv_max > 0 else 0.0

            #compute SPREAD
            spread = spread_delta_prime(global_pf_array)

            #best OBJ1
            best_obj1 = global_pf_array[:, 0].min()

            #best OBJ2
            best_obj2 = global_pf_array[:, 1].min()

            damage_costs = [sol.objectives[0] for sol in global_pareto_front]
            co2_emissions = [sol.objectives[1] for sol in global_pareto_front]

            num_solutions = len(global_pareto_front)
            
            # Plot global pareto front
            damage_costs = [sol.objectives[0] for sol in global_pareto_front]
            co2_emissions = [sol.objectives[1] for sol in global_pareto_front]
            
            """
            plt.figure(figsize=(8, 6))
            plt.scatter(damage_costs, co2_emissions, color='red')
            plt.xlabel('Damage cost')
            plt.ylabel('Emission cost')
            plt.title(f'Global Pareto Front - {instance_name} - Run {run_id}')
            plt.grid()
            plt.savefig(f'{exec_dir}/global_pareto_front.png')
            plt.close()
            """
            
            
            # Log results
            elapsed_time = time.time() - start_time
            #hypervolume = hv(global_pf_array)
            num_solutions = len(global_pareto_front)
            
            with open(f'{base_dir}/results.csv', 'a', newline='') as f:
                csv.writer(f).writerow([run_id, instance_name, num_solutions, round(elapsed_time, 2), best_obj1, best_obj2, round(hv_norm, 2), round(spread, 2)])
        