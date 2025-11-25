import pickle
from os.path import dirname, join
def data_saver(file_name: str, data: dict):
    """
    Saves the data for network, batches etc.. into a file (file_name) in a single line as: 
    data = {"networks":networks, 
        "costs":cost_values, 
        "accuracy":acc_values,
        "predictions":predictions,
        "images":batch_images,
        "labels":batch_labels
    }.
    
    Parameters:
        file_name (str): Name of the file in which the network is saved in.
        data (dict): A dictionary containing every data from the trained network.

    Returns:
        returns a file with the data written as a single line.
    """
    FILE_OUT = file_name

    with open (FILE_OUT, 'wb') as f_out: 
        pickle.dump(data, f_out)  

def data_load(file_name: str) -> dict:
    """
    Returns the data of a trained network
    data_network = {"networks":networks, 
        "costs":cost_values, 
        "accuracy":acc_values,
        "predictions":predictions,
        "images":batch_images,
        "labels":batch_labels
    }
    
    Parameters:
        file_name (str): file containing the mnist-weights.

    Returns:
        Returns the data for a trained network
    """
    with open(file_name, 'rb') as f:
        return pickle.load(f)   # Parsing the data with pickle.load

# Test
networks = [(12,1),(1,3,),(1,4)]
cost_values =[1,2,3]
acc_values =[1,2,3]
predictions = [0,0,1]
batch_images = [0,0,0]
batch_labels = ['a','b','c']

data_network = {"networks":networks, 
    "costs":cost_values, 
    "accuracy":acc_values,
    "predictions":predictions,
    "images":batch_images,
    "labels":batch_labels
}

current_dir = dirname(__file__)
folder_path = current_dir + '\\data'
file = join(folder_path, 'test_data')
data_saver(file, data_network)
print('data saved')

print('loading data')
data_l: dict = data_load(file)
print(data_l)
print(type(data_l))

