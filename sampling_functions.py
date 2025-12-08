import numpy as np

def sampling_functions(activation_function):
    if (str(activation_function)=='linear'):
        mean_zgivenv = lambda x: x
        sample_z = lambda x: x + np.random.normal(size=x.shape)
    return sample_z, mean_zgivenv
