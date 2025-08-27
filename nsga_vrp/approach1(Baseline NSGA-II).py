import random
import json
import numpy as np
from deap import base, creator, tools
from typing import List, Tuple
from utils import load_instance, spread_delta_prime
import matplotlib.pyplot as plt
import os
from classes import Client
import time
from pymoo.indicators.hv import HV
import csv
from datetime import datetime
import math

class NSGA2VRP:
    def __init__(self, clients: list[Client], depot: Client, distance_matrix, pop_size: int,
                 cx_prob: float, mut_prob: float, num_gen: int, ind_size: int):
        self.depot = depot
        self.clients = clients
        self.distance_matrix = distance_matrix
        self.setup_parameters(pop_size, cx_prob, mut_prob, num_gen, ind_size)
        self.setup_deap()

    def setup_parameters(self, pop_size: int, cx_prob: float, mut_prob: float, num_gen: int, ind_size: int):
        self.pop_size = pop_size
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.num_gen = num_gen
        self.ind_size = ind_size

    def setup_deap(self):
        creator.create('FitnessMin', base.Fitness, weights=(-1.0, -1.0))
        creator.create('Individual', list, fitness=creator.FitnessMin)

        self.toolbox = base.Toolbox()
        indices = [c.id for c in self.clients]

        self.toolbox.register('indices', random.sample, indices, self.ind_size)
        self.toolbox.register('individual', tools.initIterate, creator.Individual, self.toolbox.indices)
        self.toolbox.register('population', tools.initRepeat, list, self.toolbox.individual)

        self.toolbox.register('evaluate', self.evaluate_individual)
        self.toolbox.register('select', tools.selNSGA2)
        self.toolbox.register('mate', self.cxOrderedVrp)
        self.toolbox.register('mutate', self.mutationShuffle, indpb=0.1)

    @staticmethod
    def save_routes_to_file(instance_name: str, subroutes: list[list[int]],
                        goods_damage_cost: float, co2_emission_cost: float, folder="saved_routes"):
        os.makedirs(folder, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{instance_name}_solution_{timestamp}.json"

        data = {
            "instance": instance_name,
            "timestamp": timestamp,
            "goods_damage_cost": goods_damage_cost,
            "co2_emission_cost": co2_emission_cost,
            "routes": subroutes
        }
        filepath = os.path.join(folder, filename)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=4)

    def route_to_subroutes(self, individual: list[int], instance: dict) -> list[list[int]]:
        routes = []
        sub_route = []
        vehicle_load = 0
        vehicle_capacity = instance['vehicle_capacity']

        for customer_id in individual:
            demand = instance[f"customer_{customer_id}"]["demand"]
            if vehicle_load + demand <= vehicle_capacity:
                sub_route.append(customer_id)
                vehicle_load += demand
            else:
                routes.append(sub_route)
                sub_route = [customer_id]
                vehicle_load = demand

        if sub_route:
            routes.append(sub_route)

        return routes

    def print_routes(self, individual: list[int], instance: dict):
        subroutes = self.route_to_subroutes(individual, instance)
        for idx, sub in enumerate(subroutes, start=1):
            route_str = "0 -> " + " -> ".join(map(str, sub)) + " -> 0"
            print(f"Vehicle {idx}: {route_str}")
        goods_damage_cost, co2_emission_cost = self.evaluate_individual(individual)
        instance_name = instance.get("instance_name", "instance")
        self.save_routes_to_file(instance_name, subroutes, goods_damage_cost, co2_emission_cost)

    def print_solution(self, individual: list[int], instance: dict):
        goods_damage_cost, co2_emission_cost = self.evaluate_individual(individual)
        print("\nBest Solution Found:")
        print(f"Total route goods damage cost: {goods_damage_cost:.2f}")
        print(f"Total route CO2 emissions cost: {co2_emission_cost:.2f}")
        self.print_routes(individual, instance)

    # ---------- Objective functions ----------
    def evaluate_individual(self, individual: List[int]) -> Tuple[float, float]:
        goods_damage = self.calculate_goods_damage_cost(individual)
        co2_emission = self.calculate_co2_emission_cost(individual)
        return goods_damage, co2_emission

    def calculate_goods_damage_cost(self, route: List[int], phi=0.01, theta=1.0) -> float:
        total_damage_cost = 0.0
        current_time = self.depot.ready_time
        last_location = 0

        for client_id in route:
            client = next(c for c in self.clients if str(c.id) == str(client_id))
            travel_time = self.distance_matrix[last_location][int(client_id)]
            current_time += travel_time
            freshness = np.exp(-phi * (current_time - self.depot.ready_time))
            damage = client.demand * (1 - freshness)
            total_damage_cost += theta * damage
            current_time = max(current_time, client.ready_time) + client.service_time
            last_location = int(client.id)

        return total_damage_cost

    def calculate_co2_emission_cost(self, route: List[int], efCO2=1.0, ek=1.0, ak=0.05) -> float:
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

        distance = self.distance_matrix[last_location][0]
        total_emission += distance * efCO2 * (ek + ak * current_load)
        return total_emission
    def mutationShuffle(self, individual: List[int], indpb: float) -> Tuple[List[int]]:
        size = len(individual)
        for i in range(size):
            if random.random() < indpb:
                swap_idx = random.randint(0, size - 2)
                if swap_idx >= i:
                    swap_idx += 1
                individual[i], individual[swap_idx] = individual[swap_idx], individual[i]
        return (individual,)

    def cxOrderedVrp(self, ind1: List[int], ind2: List[int]) -> Tuple[List[int], List[int]]:
        size = len(ind1)
        a, b = sorted(random.sample(range(size), 2))

        def ox_crossover(parent1, parent2):
            child = [None] * size
            child[a:b+1] = parent1[a:b+1]
            p2_idx = (b + 1) % size
            c_idx = (b + 1) % size
            while None in child:
                if parent2[p2_idx] not in child:
                    child[c_idx] = parent2[p2_idx]
                    c_idx = (c_idx + 1) % size
                p2_idx = (p2_idx + 1) % size
            return child

        return creator.Individual(ox_crossover(ind1, ind2)), creator.Individual(ox_crossover(ind2, ind1))

    def run(self):
        pop = self.toolbox.population(n=self.pop_size)
        invalid_ind = [ind for ind in pop if not ind.fitness.valid]
        fitnesses = map(self.toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        pareto_front = tools.ParetoFront()
        for gen in range(self.num_gen):
            print(f'============== GENERATION {gen} ==============')
            pop = self.toolbox.select(pop, len(pop))
            offspring = tools.selTournamentDCD(pop, len(pop))
            offspring = [self.toolbox.clone(ind) for ind in offspring]

            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < self.cx_prob:
                    self.toolbox.mate(child1, child2)
                    del child1.fitness.values, child2.fitness.values

            for mutant in offspring:
                if random.random() < self.mut_prob:
                    self.toolbox.mutate(mutant)
                    del mutant.fitness.values

            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = map(self.toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit

            pop = self.toolbox.select(pop + offspring, self.pop_size)
            pareto_front.update(pop)

        return pop, pareto_front

if __name__ == "__main__":
    instances = ["R101", "R102","R201","R202", "C101","C102","C201","C202", "RC101", "RC102", "RC201", "RC202"]
    num_runs = 3
    pop_size, cx_prob, mut_prob, num_gen = 800, 0.9, 0.01, 400
    
    base_dir = "./experiments/approach1"
    os.makedirs(base_dir, exist_ok=True)
    
    results_file = f'{base_dir}/results.csv'

    with open(results_file, 'w', newline='') as f:
        csv.writer(f).writerow(['RunID', 'Instance', 'NumSolutions', 'Time(s)',
                                'BestObj1', 'BestObj2', 'HVNorm', 'Spread'])
        
    for instance_name in instances:
        instance_path = f'./data/json/{instance_name}.json'
        
        instance = load_instance(instance_path)

        depot = Client(0, 0, instance['depot']['coordinates']['x'], instance['depot']['coordinates']['y'],
                       instance['depot']['ready_time'], instance['depot']['due_time'], instance['depot']['service_time'])
        capacity = instance['vehicle_capacity']
        clients = [
            Client(
                id=value['id'],
                x=value['coordinates']['x'],
                y=value['coordinates']['y'],
                demand=value['demand'],
                ready_time=value['ready_time'],
                due_time=value['due_time'],
                service_time=value['service_time']
            )
            for key, value in instance.items() if key.startswith('customer_')
        ]
        

        distance_matrix = instance['distance_matrix']
        ref_point = [2000.0, 9000.0]

        for run_id in range(num_runs):
            print(f"\n=== Run {run_id} ===")
            start_time = time.time()

            ga = NSGA2VRP(clients, depot, distance_matrix, pop_size, cx_prob, mut_prob, num_gen, len(clients))
            pop, pareto_front = ga.run()

            if not pareto_front:
                print("No solutions found in Pareto front.")
                continue

            pf_array = np.array([ind.fitness.values for ind in pareto_front])
            if pf_array.ndim == 1:
                pf_array = pf_array.reshape(1, -1)

            ideal_point = pf_array.min(axis=0)
            nadir_point = pf_array.max(axis=0)
            ref_point = nadir_point + 0.1 * (nadir_point - ideal_point)
            hv_indicator = HV(ref_point=ref_point)

            hypervolume = hv_indicator(pf_array)
            hv_max = np.prod(ref_point - ideal_point)
            hv_norm = hypervolume / hv_max if hv_max > 0 else 0.0
            spread = spread_delta_prime(pf_array)

            best_obj1 = pf_array[:, 0].min()
            best_obj2 = pf_array[:, 1].min()

            best_ind = pareto_front[0]
            ga.print_solution(best_ind, instance)

            elapsed_time = time.time() - start_time
            num_solutions = len(pareto_front)

            with open(results_file, 'a', newline='') as f:
                csv.writer(f).writerow([
                    run_id, instance_name, num_solutions,
                    round(elapsed_time, 2), best_obj1, best_obj2,
                    round(hv_norm, 2), round(spread, 2)
                ])
