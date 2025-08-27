from plots.plotVehicleRoutes import *
from plots.plotGenerations import *
import json




if __name__ == "__main__":
    createAllFitnessPlots()
    allpaths, csv_files = loadResultPaths()
    for eachpath in allpaths:
        instance = loadCsv(eachpath)
        best_route_column = instance['best_one']
        best_last_one = best_route_column.iloc[-1]
        csv_title = eachpath.split("/")[-1][:-4]
        best_last_one = json.loads(best_last_one)
        plotRoute(best_last_one, csv_title)


