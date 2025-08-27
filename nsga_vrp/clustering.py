import matplotlib.pyplot as plt
from nsga_vrp.utils import load_instance
from sklearn.cluster import KMeans
from typing import Dict
from sklearn.preprocessing import MinMaxScaler
from typing import List, Tuple
from classes import Client, Cluster
from nsga_vrp.iterated_local_search import ils
import numpy as np



def create_feature_vectors(clients: List[Client]):
    features = []
    for client in clients:
        features.append([client.y, client.due_time])
    
    scaler = MinMaxScaler()
    normalized_features = scaler.fit_transform(features)
    return normalized_features


def initialize_centroids_kmeans(clients: List[Client], k: int) -> List[Tuple[float, float]]:

    features = create_feature_vectors(clients)
    kmeans = KMeans(
        n_clusters=k,
        init='k-means++',
        n_init=10,
        max_iter=300,
        tol=1e-04,
        random_state=42
    )
    
    kmeans.fit(features)
    centroids = [(centroid[0], centroid[1]) for centroid in kmeans.cluster_centers_]
    
    print(f'Initialized {len(centroids)} centroids using K-means++')
    return centroids


def assign_clients_to_clusters(clients: List[Client], centroids: List[Tuple[float, float]], 
                              capacity: int) -> Tuple[List[Cluster], List[Client]]:
    clusters = [Cluster(i, [], capacity) for i in range(len(centroids))]
    unassigned = []
    sorted_clients = sorted(clients, key=lambda x: x.demand, reverse=True)
    
    for client in sorted_clients:
        best_cluster = None
        best_score = -float('inf')
        
        for i, (cent_x, cent_y) in enumerate(centroids):
            cluster = clusters[i]
            if cluster.can_add(client):
                dist = client.distance_to_point(cent_x, cent_y)
            
                if dist < 1e-6:  
                    score = float('inf')
                else:
                    capacity_score = cluster.remaining_capacity / capacity
                    distance_score = 1 / (1 + dist)  
                    score = distance_score * capacity_score
                
                if score > best_score:
                    best_score = score
                    best_cluster = i
        
        if best_cluster is not None:
            clusters[best_cluster].add_client(client)
        else:
            unassigned.append(client)
    clusters = [cluster for cluster in clusters if cluster.clients]
    
    return clusters, unassigned


def merge_small_clusters(clusters: List[Cluster], min_utilization: float = 0.2) -> List[Cluster]:
  
    small_clusters = [cluster for cluster in clusters 
                     if cluster.get_utilization() < min_utilization * 100 and cluster.clients]
    
    remaining_clusters = [cluster for cluster in clusters 
                         if cluster.get_utilization() >= min_utilization * 100]
    for small_cluster in small_clusters:
        clients_to_redistribute = small_cluster.clients[:]
        for client in clients_to_redistribute:
            small_cluster.remove_client(client)
        unassigned = []
        for client in clients_to_redistribute:
            best_cluster = None
            best_score = -float('inf')
            
            for cluster in remaining_clusters:
                if cluster.can_add(client):
                    cent_x, cent_y = cluster.get_centroid()
                    dist = client.distance_to_point(cent_x, cent_y)
                    score = (1 / (1 + dist)) * (cluster.remaining_capacity / cluster.capacity)
                    
                    if score > best_score:
                        best_score = score
                        best_cluster = cluster
            
            if best_cluster is not None:
                best_cluster.add_client(client)
            else:
                unassigned.append(client)

        if unassigned:
            new_cluster_id = max(cluster.id for cluster in remaining_clusters) + 1
            new_cluster = Cluster(new_cluster_id, [], small_cluster.capacity)
            for client in unassigned:
                new_cluster.add_client(client)
            remaining_clusters.append(new_cluster)
    
    return remaining_clusters


def centroids_converged(old_centroids: List[Tuple[float, float]], 
                       new_centroids: List[Tuple[float, float]], 
                       tolerance: float = 1e-4) -> bool:
    if len(old_centroids) != len(new_centroids):
        return False
    
    for (old_x, old_y), (new_x, new_y) in zip(old_centroids, new_centroids):
        dist = ((old_x - new_x)**2 + (old_y - new_y)**2)**0.5
        if dist > tolerance:
            return False
    return True


def capacitated_kmeans(clients: List[Client], k: int, capacity: int, 
                      max_iters: int = 100) -> Dict:
    print(f"Starting capacitated K-means with {len(clients)} clients, k={k}, capacity={capacity}")

    centroids = initialize_centroids_kmeans(clients, k)
    
    for iteration in range(max_iters):
        print(f"Iteration {iteration + 1}/{max_iters}")
        clusters, unassigned = assign_clients_to_clusters(clients, centroids, capacity)
        next_cluster_id = len(clusters)
        while unassigned:
            client = unassigned.pop(0)
            new_cluster = Cluster(next_cluster_id, [], capacity)
            new_cluster.add_client(client)
            clusters.append(new_cluster)
            next_cluster_id += 1
        clusters = merge_small_clusters(clusters)
        old_centroids = centroids.copy()
        new_centroids = [cluster.get_centroid() for cluster in clusters]
        if centroids_converged(old_centroids, new_centroids):
            print(f"Converged after {iteration + 1} iterations")
            break
        
        centroids = new_centroids
    else:
        print(f"Reached maximum iterations ({max_iters})")
    total_demand = sum(client.demand for client in clients)
    
    return {
        'clusters': clusters,
        'centroids': centroids,
        'total_demand': total_demand,
        'capacity': capacity,
        'num_clusters': len(clusters)
    }


def get_average_utilization(clusters: List[Cluster]) -> float:
    if not clusters:
        return 0.0
    total_utilization = sum(cluster.get_utilization() for cluster in clusters)
    return total_utilization / len(clusters)


def plot_clusters(result: Dict, depot: Client, save_path: str):
    clusters = result['clusters']
    centroids = result['centroids']
    capacity = result['capacity']
    
    plt.figure(figsize=(12, 8))
    colors = plt.cm.tab10.colors

    plt.plot(depot.x, depot.y, 'ks', markersize=15, label='Depot', markeredgewidth=2)
    
    for i, cluster in enumerate(clusters):
        if not cluster.clients:
            continue
        xs = [client.x for client in cluster.clients]
        ys = [client.y for client in cluster.clients]
        utilization = cluster.get_utilization()
        print(cluster.id)
        plt.scatter(xs, ys, color=colors[i % len(colors)], 
                   label=f'Cluster {cluster.id+1} (Util: {utilization:.1f}%)', 
                   alpha=0.7, s=50)
    for i, (cent_x, cent_y) in enumerate(centroids):
        plt.plot(cent_x, cent_y, 'kx', markersize=12, markeredgewidth=3)
        plt.annotate(f'C{i+1}', (cent_x, cent_y), xytext=(5, 5), 
                    textcoords='offset points', fontsize=10, fontweight='bold')
    
    plt.title("Capacitated K-Means Clustering Results")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    for cluster in clusters:
        if cluster.clients:
            print(f"Cluster {cluster.id+1}: {len(cluster.clients)} clients, "
                  f"demand: {cluster.total_demand}, utilization: {cluster.get_utilization():.1f}%")


def plot_cluster_list(clusters: List[Cluster], depot: Client, save_path: str = None, 
                     show_plot: bool = False, title: str = "Clustering Results"):
    plt.figure(figsize=(12, 8))
    colors = plt.cm.tab10.colors
    
    plt.plot(depot.x, depot.y, 'ks', markersize=15, label='Depot', markeredgewidth=2)

    for i, cluster in enumerate(clusters):
        if not cluster.clients:
            continue
        xs = [client.x for client in cluster.clients]
        ys = [client.y for client in cluster.clients]
        utilization = cluster.get_utilization()
        
        plt.scatter(xs, ys, color=colors[i % len(colors)], 
                   label=f'Cluster {cluster.id+1} (Util: {utilization:.1f}%)', 
                   alpha=0.7, s=50)
        
        cent_x, cent_y = cluster.get_centroid()
        plt.plot(cent_x, cent_y, 'kx', markersize=12, markeredgewidth=3)
        plt.annotate(f'C{cluster.id+1}', (cent_x, cent_y), xytext=(5, 5), 
                    textcoords='offset points', fontsize=10, fontweight='bold')
    
    plt.title(title)
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()

    print(f"\nClustering Statistics:")
    print(f"Total clusters: {len(clusters)}")
    print(f"Total clients: {sum(len(cluster.clients) for cluster in clusters)}")
    print(f"Total demand: {sum(cluster.total_demand for cluster in clusters)}")
    if clusters:
        print(f"Vehicle capacity: {clusters[0].capacity}")
        print(f"Average cluster utilization: {get_average_utilization(clusters):.1f}%")
    for cluster in clusters:
        if cluster.clients:
            print(f"Cluster {cluster.id+1}: {len(cluster.clients)} clients, "
                  f"demand: {cluster.total_demand}, utilization: {cluster.get_utilization():.1f}%")


def run_clustering(clients: list[Client], capacity:int, k: int, max_iters: int = 100) -> Tuple[List[Cluster], Client]:

    result = capacitated_kmeans(clients, k, capacity, max_iters)
    clusters = result['clusters']  
    return clusters
        

if __name__ == "__main__":
   instance = load_instance('./data/json/R101.json')

   capacity = instance['vehicle_capacity']
   
   depot = Client(0, 0, instance['depot']['coordinates']['x'], instance['depot']['coordinates']['y'], instance['depot']['ready_time'], instance['depot']['due_time'], instance['depot']['service_time'] )

   clients = []
   for key, value in instance.items():
    if key.startswith('customer_'):
        clients.append(Client(
            id=value['id'],
            x=value['coordinates']['x'],
            y=value['coordinates']['y'],
            demand=value['demand'],

            ready_time=value['ready_time'],
            due_time=value['due_time'],
            service_time=value['service_time']
        ))
    
 
   k = 9
   clusters = run_clustering(clients, capacity, k)
    
   plot_cluster_list(clusters, depot, save_path="clustering_plot_k9.png", 
                     title="Capacitated K-Means Clustering Results")
    
   new_clusters = ils(clusters, capacity)
   print(len(new_clusters))
   plot_cluster_list(new_clusters, depot, save_path="post_clustering_refinement_plot_k9.png", 
                     title="Capacitated K-Means Clustering Results")