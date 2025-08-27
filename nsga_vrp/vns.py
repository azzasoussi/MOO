import random
import copy
from typing import List, Dict, Tuple
from classes import Client
from nsga_vrp.combination import Solution

def relocate_client(source_route: List[int], target_route: List[int], 
                   client_pos: int) -> Tuple[List[int], List[int]]:

    if client_pos >= len(source_route):
        return source_route, target_route
    
    client_id = source_route[client_pos]
    new_source = source_route[:client_pos] + source_route[client_pos+1:]
    new_target = target_route + [client_id]
    
    return new_source, new_target

def swap_clients(route1: List[int], route2: List[int], 
                pos1: int, pos2: int) -> Tuple[List[int], List[int]]:

    if pos1 >= len(route1) or pos2 >= len(route2):
        return route1, route2
    
    new_route1 = route1.copy()
    new_route2 = route2.copy()
    
    new_route1[pos1], new_route2[pos2] = route2[pos2], route1[pos1]
    
    return new_route1, new_route2

def check_capacity(route: List[int], clients: List[Client], capacity: int) -> bool:
    client_dict = {c.id: c for c in clients}
    total_demand = sum(client_dict[client_id].demand for client_id in route)
    return total_demand <= capacity

def evaluate_route(route: List[int], clients: List[Client], depot: Client, 
                  distance_matrix) -> Tuple[float, float]:
    if not route:
        return 0.0, 0.0
        
    client_dict = {c.id: c for c in clients}
    route_clients = [client_dict[client_id] for client_id in route]

    goods_damage = 0.0
    current_time = depot.ready_time
    last_location = 0
    phi, theta = 0.01, 1.0
    
    for client in route_clients:
        travel_time = distance_matrix[last_location][int(client.id)]
        current_time += travel_time
        freshness = (current_time - depot.ready_time) * (-phi)
        freshness = min(0, freshness)  # Avoid overflow
        damage = client.demand * (1 - (freshness * phi + 1))
        goods_damage += theta * damage
        current_time = max(current_time, client.ready_time) + client.service_time
        last_location = int(client.id)
    
    co2_emission = 0.0
    last_location = 0
    current_load = sum(c.demand for c in route_clients)
    efCO2, ek, ak = 1.0, 1.0, 0.05
    
    for client in route_clients:
        distance = distance_matrix[last_location][int(client.id)]
        emission = distance * efCO2 * (ek + ak * current_load)
        co2_emission += emission
        current_load -= client.demand
        last_location = int(client.id)
    
    distance = distance_matrix[last_location][0]
    co2_emission += distance * efCO2 * (ek + ak * current_load)
    
    return goods_damage, co2_emission

def vns_relocate(pareto_fronts: Dict[str, List[Solution]], 
                clients: List[Client], depot: Client, 
                distance_matrix, capacity: int) -> Dict[str, List[Solution]]:
    improved_fronts = copy.deepcopy(pareto_fronts)
    cluster_ids = list(pareto_fronts.keys())
    
    for source_id in cluster_ids:
        for target_id in cluster_ids:
            if source_id == target_id:
                continue
                
            source_solutions = improved_fronts[source_id]
            target_solutions = improved_fronts[target_id]
            
            for i, source_sol in enumerate(source_solutions):
                if len(source_sol.route) <= 1: 
                    continue
                    
                for j, target_sol in enumerate(target_solutions):
                    for k in range(len(source_sol.route)):
                        new_source, new_target = relocate_client(
                            source_sol.route, target_sol.route, k)
                        
                        if not check_capacity(new_target, clients, capacity):
                            continue
                        
                        new_source_obj = evaluate_route(new_source, clients, depot, distance_matrix)
                        new_target_obj = evaluate_route(new_target, clients, depot, distance_matrix)

                        source_improved = (new_source_obj[0] < source_sol.objectives[0] or 
                                         new_source_obj[1] < source_sol.objectives[1])
                        target_improved = (new_target_obj[0] < target_sol.objectives[0] or 
                                         new_target_obj[1] < target_sol.objectives[1])
                        
                        if source_improved or target_improved:
                            improved_fronts[source_id][i] = Solution(new_source, new_source_obj)
                            improved_fronts[target_id][j] = Solution(new_target, new_target_obj)
                            return improved_fronts  
    
    return improved_fronts

def vns_swap(pareto_fronts: Dict[str, List[Solution]], 
            clients: List[Client], depot: Client, 
            distance_matrix, capacity: int) -> Dict[str, List[Solution]]:
    improved_fronts = copy.deepcopy(pareto_fronts)
    cluster_ids = list(pareto_fronts.keys())
    
    for id1 in cluster_ids:
        for id2 in cluster_ids:
            if id1 >= id2: 
                continue
                
            solutions1 = improved_fronts[id1]
            solutions2 = improved_fronts[id2]
            
            for i, sol1 in enumerate(solutions1):
                for j, sol2 in enumerate(solutions2):
                    for k1 in range(len(sol1.route)):
                        for k2 in range(len(sol2.route)):
                            new_route1, new_route2 = swap_clients(
                                sol1.route, sol2.route, k1, k2)
                            
                            if (not check_capacity(new_route1, clients, capacity) or 
                                not check_capacity(new_route2, clients, capacity)):
                                continue
                            new_obj1 = evaluate_route(new_route1, clients, depot, distance_matrix)
                            new_obj2 = evaluate_route(new_route2, clients, depot, distance_matrix)

                            improved1 = (new_obj1[0] < sol1.objectives[0] or 
                                       new_obj1[1] < sol1.objectives[1])
                            improved2 = (new_obj2[0] < sol2.objectives[0] or 
                                       new_obj2[1] < sol2.objectives[1])
                            
                            if improved1 or improved2:
                                improved_fronts[id1][i] = Solution(new_route1, new_obj1)
                                improved_fronts[id2][j] = Solution(new_route2, new_obj2)
                                return improved_fronts  
    
    return improved_fronts

def vns(pareto_fronts: Dict[str, List[Solution]], 
              clients: List[Client], depot: Client, 
              distance_matrix, capacity: int, 
              max_iterations: int = 3) -> Dict[str, List[Solution]]:

    current_fronts = copy.deepcopy(pareto_fronts)
    
    for iteration in range(max_iterations):
        print(f"VNS iteration {iteration + 1}/{max_iterations}")
        
        new_fronts = vns_relocate(current_fronts, clients, depot, distance_matrix, capacity)
        if new_fronts != current_fronts:
            current_fronts = new_fronts
            print("  Improvement with relocate")
            continue
        new_fronts = vns_swap(current_fronts, clients, depot, distance_matrix, capacity)
        if new_fronts != current_fronts:
            current_fronts = new_fronts
            print("  Improvement with swap")
            continue
        
        print("  No improvement found")
        break
    
    return current_fronts