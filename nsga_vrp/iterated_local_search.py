import copy
import random
from classes import Cluster


def compute_cluster_cost(cluster):
    if not cluster or not getattr(cluster, "clients", None):
        return 0
    x_mean = sum(c.x for c in cluster.clients) / len(cluster.clients)
    y_mean = sum(c.y for c in cluster.clients) / len(cluster.clients)

    return sum((c.x - x_mean) ** 2 + (c.y - y_mean) ** 2 for c in cluster.clients)


def compute_total_cost(clusters):
    return sum(compute_cluster_cost(cluster) for cluster in clusters)


def local_search(clusters, capacity):
    improved = True
    while improved:
        improved = False
        for i, cluster_from in enumerate(clusters):
            for j, cluster_to in enumerate(clusters):
                if i == j:
                    continue
                for customer in cluster_from.clients:
                    if sum(c.demand for c in cluster_to.clients) + customer.demand <= capacity:
                        new_cluster_from =  Cluster('new_cluster_from', [], capacity )
                        new_cluster_to = Cluster('new_cluster_to', [], capacity )
                        new_cluster_from.clients = [c for c in cluster_from.clients if c != customer]
                        new_cluster_to.clients = cluster_to.clients + [customer]
                        old_cost = compute_cluster_cost(cluster_from) + compute_cluster_cost(cluster_to)
                        new_cost = compute_cluster_cost(new_cluster_from) + compute_cluster_cost(new_cluster_to)
                        if new_cost < old_cost:
                            clusters[i].clients = new_cluster_from.clients
                            clusters[j].clients = new_cluster_to.clients
                            improved = True
                            break
                if improved:
                    break
            if improved:
                break
    return clusters


def perturbation(clusters):
    new_clusters = copy.deepcopy(clusters)
    print(new_clusters)
    for _ in range(3):
        i, j = random.sample(range(len(new_clusters)), 2)
        if new_clusters[i] and new_clusters[j]:
            a = random.choice(new_clusters[i].clients)
            b = random.choice(new_clusters[j].clients)
            new_clusters[i].clients.remove(a)
            new_clusters[j].clients.remove(b)
            new_clusters[i].clients.append(b)
            new_clusters[j].clients.append(a)
    return new_clusters


def ils(initial_clusters, capacity, max_iterations=100):
    best_solution = copy.deepcopy(initial_clusters)
    best_cost = compute_total_cost(best_solution)

    current_solution = copy.deepcopy(initial_clusters)
    for _ in range(max_iterations):
        
        current_solution = local_search(current_solution, capacity)
        current_cost = compute_total_cost(current_solution)

        if current_cost < best_cost:
            best_solution = copy.deepcopy(current_solution)
            best_cost = current_cost

        current_solution = perturbation(best_solution)

    return best_solution