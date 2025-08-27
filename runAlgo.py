from nsga_vrp.NSGA2 import *
import argparse

def main():
    """
    Main function to run the NSGA-II algorithm for VRP with time windows.
    Objectives:
    1. Minimize time window violations (in time units)
    2. Minimize route cost (in distance units)
    """
    # Parsing arguments
    parser = argparse.ArgumentParser(
        description='NSGA-II for Vehicle Routing Problem with Time Windows'
    )
    parser.add_argument('--instance_name', 
                       type=str, 
                       default="./data/json/Input_Data.json",
                       help="Path to the input JSON file")
    
    parser.add_argument('--popSize', 
                       type=int, 
                       default=400,
                       help="Population size for NSGA-II")
    
    parser.add_argument('--crossProb', 
                       type=float, 
                       default=0.85,
                       help="Crossover probability (default: 0.85)")
    
    parser.add_argument('--mutProb',    
                       type=float, 
                       default=0.02,
                       help="Mutation probability (default: 0.02)")
    
    parser.add_argument('--numGen', 
                       type=int, 
                       default=2000,
                       help="Number of generations to run")
    
    parser.add_argument('--speed',
                       type=float,
                       default=1.0,
                       help="Vehicle speed in distance units per time unit (default: 1.0)")

    args = parser.parse_args()

    # Print configuration
    print("\nNSGA-II Configuration:")
    print("-" * 50)
    print(f"Instance file: {args.instance_name}")
    print(f"Population size: {args.popSize}")
    print(f"Crossover probability: {args.crossProb}")
    print(f"Mutation probability: {args.mutProb}")
    print(f"Number of generations: {args.numGen}")
    print(f"Vehicle speed: {args.speed} distance units/time unit")
    print("-" * 50)
    print("\nObjectives:")
    print("1. Minimize time window violations (in time units)")
    print("2. Minimize route cost (in distance units)")
    print("-" * 50 + "\n")

    # Initialize NSGA-II
    nsgaObj = nsgaAlgo()

    # Setting parameters
    nsgaObj.json_instance = load_instance(args.instance_name)
    nsgaObj.pop_size = args.popSize
    nsgaObj.cross_prob = args.crossProb
    nsgaObj.mut_prob = args.mutProb
    nsgaObj.num_gen = args.numGen
    
    # Update evaluate function with speed parameter
    nsgaObj.toolbox.register('evaluate', eval_individual_fitness, 
                           instance=nsgaObj.json_instance, 
                           unit_cost=1.0,
                           speed=args.speed)

    # Run algorithm
    print("Starting NSGA-II optimization...")
    nsgaObj.runMain()

    # Print final results
    print("\nOptimization Complete!")
    print("-" * 50)
    print("Best solution found:")
    print(f"Time window violations: {nsgaObj.best_individual.fitness.values[0]:.2f} time units")
    print(f"Total route cost: {nsgaObj.best_individual.fitness.values[1]:.2f} distance units")
    
    # Print route details
    print("\nRoute details:")
    routes = routeToSubroute(nsgaObj.best_individual, nsgaObj.json_instance)
    print(f"Number of routes: {len(routes)}")
    printRoute(routes)

if __name__ == "__main__":
    main()
