import numpy as np
import matplotlib.pyplot as plt


class Client:
    def __init__(self, id, demand, x, y, ready_time, due_time, service_time):
        self.id = id
        self.demand = demand
        self.x = x
        self.y = y
        self.ready_time = ready_time
        self.due_time = due_time
        self.service_time = service_time
        self.cluster_id = None

    def distance_to(self, other):
        return ((self.x - other.x)**2 + (self.y - other.y)**2) ** 0.5

    def distance_to_point(self, x, y):
        return ((self.x - x)**2 + (self.y - y)**2) ** 0.5


class Cluster:
    def __init__(self, id, clients, capacity):
        self.id = id
        self.clients = clients
        self.capacity = capacity
        self.update_stats()

    def update_stats(self):
        self.total_demand = sum(c.demand for c in self.clients)
        self.remaining_capacity = self.capacity - self.total_demand

    def can_add(self, client):
        return self.remaining_capacity >= client.demand

    def add_client(self, client):
        if self.can_add(client):
            self.clients.append(client)
            client.cluster_id = self.id
            self.update_stats()
            return True
        return False

    def remove_client(self, client):
        if client in self.clients:
            self.clients.remove(client)
            client.cluster_id = None
            self.update_stats()
            return True
        return False

    def copy(self):
        return Cluster(self.id, self.clients[:], self.capacity)

    def get_centroid(self):
        if not self.clients:
            return (0, 0)
        mean_x = sum(client.x for client in self.clients) / len(self.clients)
        mean_y = sum(client.y for client in self.clients) / len(self.clients)
        return (mean_x, mean_y)

    def get_utilization(self):
        return (self.total_demand / self.capacity) * 100 if self.capacity > 0 else 0