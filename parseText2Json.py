from nsga_vrp.utils import converttext2json

def main(file_name):
    converttext2json(file_name)

if __name__ == "__main__":
    instances = ['c102', 'c201', 'c202', 'r102', 'r201', 'r202', 'rc102', 'rc201', 'rc202' ]
    for instance in instances: 
        main(instance)