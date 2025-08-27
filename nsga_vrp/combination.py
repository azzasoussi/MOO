import itertools
from typing import List, Dict, Tuple, Any, Optional
import numpy as np
from dataclasses import dataclass

@dataclass
class Solution:
    route: Any  
    objectives: List[float] 
    
    def __hash__(self):
        return hash((tuple(self.route) if isinstance(self.route, list) else self.route, 
                    tuple(self.objectives)))

def dominates(sol1: Solution, sol2: Solution) -> bool:
    at_least_one_better = False
    for obj1, obj2 in zip(sol1.objectives, sol2.objectives):
        if obj1 > obj2: 
            return False
        elif obj1 < obj2:  
            at_least_one_better = True
    return at_least_one_better

def get_pareto_front_incremental(solutions: List[Solution]) -> List[Solution]:
    if not solutions:
        return []
    
    pareto_front = []
    for i, candidate in enumerate(solutions):
        is_dominated = False
        for pareto_sol in pareto_front:
            if dominates(pareto_sol, candidate):
                is_dominated = True
                break
        
        if not is_dominated:
            pareto_front = [sol for sol in pareto_front if not dominates(candidate, sol)]
            pareto_front.append(candidate)
        
        # Progress indicator
        if (i + 1) % 100000 == 0 or i + 1 == len(solutions):
            progress = (i + 1) / len(solutions)
            bar_length = 50
            filled = int(bar_length * progress)
            bar = '█' * filled + '░' * (bar_length - filled)
            print(f"\r[{bar}] {progress*100:.1f}% ({i+1:,}/{len(solutions):,}) - Pareto front size: {len(pareto_front)}", end='', flush=True)
    
    print()
    return pareto_front

def aggregate_solutions(solution_combination: Tuple[Solution, ...], 
                        aggregation_method: str = 'sum') -> Solution:
    if not solution_combination:
        raise ValueError("Empty solution combination")
    
    combined_route = []
    for sol in solution_combination:
        cluster_route = list(sol.route) if isinstance(sol.route, list) else [sol.route]
        if not combined_route or combined_route[-1] != 0:
            combined_route.append(0)
        
        combined_route.extend(cluster_route)
        combined_route.append(0) 
    n_objectives = len(solution_combination[0].objectives)
    combined_objectives = [0.0] * n_objectives
    
    if aggregation_method == 'sum':
        for sol in solution_combination:
            for i, obj_val in enumerate(sol.objectives):
                combined_objectives[i] += obj_val
    elif aggregation_method == 'max':
        for i in range(n_objectives):
            combined_objectives[i] = max(sol.objectives[i] for sol in solution_combination)
    elif aggregation_method == 'weighted_sum':
        weights = [1.0 / len(solution_combination)] * len(solution_combination)
        for j, sol in enumerate(solution_combination):
            for i, obj_val in enumerate(sol.objectives):
                combined_objectives[i] += weights[j] * obj_val
    
    return Solution(route=combined_route, objectives=combined_objectives)

def combine_cluster_pareto_fronts(cluster_pareto_fronts: Dict[int, List[Solution]], 
                                aggregation_method: str = 'sum',
                                max_combinations: Optional[int] = None) -> List[Solution]:
    if not cluster_pareto_fronts:
        return []
    
    cluster_ids = sorted(cluster_pareto_fronts.keys())
    pareto_fronts_ordered = [cluster_pareto_fronts[cid] for cid in cluster_ids]
    total_combinations = 1
    for front in pareto_fronts_ordered:
        total_combinations *= len(front)
    
    print(f"Exploring {total_combinations} combinations across {len(cluster_ids)} clusters")
    all_combinations = list(itertools.product(*pareto_fronts_ordered))
    if max_combinations and len(all_combinations) > max_combinations:
        print(f"Limiting to {max_combinations} combinations")
        import random
        all_combinations = random.sample(all_combinations, max_combinations)
    global_candidates = []
    for i, combination in enumerate(all_combinations):
        try:
            aggregated_solution = aggregate_solutions(combination, aggregation_method)
            global_candidates.append(aggregated_solution)
        except Exception as e:
            print(f"Error aggregating combination: {e}")
            continue
        if (i + 1) % 10000 == 0 or i + 1 == len(all_combinations):
            progress = (i + 1) / len(all_combinations)
            bar_length = 50
            filled = int(bar_length * progress)
            bar = '█' * filled + '░' * (bar_length - filled)
            print(f"\r[{bar}] {progress*100:.1f}% ({i+1:,}/{len(all_combinations):,})", end='', flush=True)
    
    # Extract global Pareto front
    global_pareto_front = get_pareto_front_incremental(global_candidates)
    
    print(f"Global Pareto front contains {len(global_pareto_front)} solutions")
    return global_pareto_front

def tree_based_combination_with_pruning(cluster_pareto_fronts: Dict[int, List[Solution]], 
                                      aggregation_method: str = 'sum',
                                      prune_threshold: float = 0.1) -> List[Solution]:
    if not cluster_pareto_fronts:
        return []
    
    cluster_ids = sorted(cluster_pareto_fronts.keys())
    current_level_solutions = [
        Solution(route=[sol.route], objectives=sol.objectives) 
        for sol in cluster_pareto_fronts[cluster_ids[0]]
    ]
    for level, cluster_id in enumerate(cluster_ids[1:], 1):
        next_level_solutions = []
        cluster_solutions = cluster_pareto_fronts[cluster_id]
        
        print(f"Level {level}: Expanding {len(current_level_solutions)} × {len(cluster_solutions)} combinations")
        for current_sol in current_level_solutions:
            for cluster_sol in cluster_solutions:
                new_route = current_sol.route + [cluster_sol.route]
                if aggregation_method == 'sum':
                    new_objectives = [
                        curr_obj + clust_obj 
                        for curr_obj, clust_obj in zip(current_sol.objectives, cluster_sol.objectives)
                    ]
                else:
                    temp_combination = (current_sol, cluster_sol)
                    aggregated = aggregate_solutions(temp_combination, aggregation_method)
                    new_objectives = aggregated.objectives
                
                next_level_solutions.append(Solution(route=new_route, objectives=new_objectives))
        if len(next_level_solutions) > 100:  
            pareto_front = get_pareto_front_incremental(next_level_solutions)
            n_keep = max(len(pareto_front), int(len(next_level_solutions) * (1 - prune_threshold)))
            next_level_solutions.sort(key=lambda s: s.objectives[0])
            current_level_solutions = next_level_solutions[:n_keep]
        else:
            current_level_solutions = next_level_solutions

    global_pareto_front = get_pareto_front_incremental(current_level_solutions)
    print(f"Final global Pareto front: {len(global_pareto_front)} solutions")
    
    return global_pareto_front

