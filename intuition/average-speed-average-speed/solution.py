import numpy as np
def average_speed(speeds):
    time = len(speeds)/np.sum([1/speed for speed in speeds])
    return time