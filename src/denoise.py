import numpy as np
from scipy.ndimage import gaussian_filter,uniform_filter, median_filter 
from skimage.restoration import denoise_bilateral
def denoise(x, name="none", kernel_size=3, sigma=1.0):
    ## input x is 4D (N,32,32,3). smooth only x[1] and x[2] which is every x-y axis of the images 
    k = (1,kernel_size,kernel_size,1)

    if name not in ["gaussian","box","median","bilateral","none"]:
        raise ValueError("filter not supported")

    if name == "gaussian": 
        ## assumptions : nearby pixels are more important.
        kernel = (0.0,sigma,sigma,0.0) ## only apply to x,y axis
        smoothed_x = gaussian_filter(x,sigma=kernel)
      
    elif name == "box" : 
        ## take average of the windows 
        smoothed_x = uniform_filter(x,size=k)

    elif name == "median":
         ## take median of the windows 
        smoothed_x = median_filter(x,size=k)

    elif name == "bilateral": 
        ## a gaussian + data depedent veto. 
        ## Spatial : nearby pixels are more important.
        ## Range : pixel of similar brightness are more important. 
        smoothed_x = np.stack([denoise_bilateral(i,sigma_color=sigma,sigma_spatial=max(kernel_size//2,1),channel_axis=-1) for i in x])
        return smoothed_x

    elif name == "none": 
        smoothed_x = x 

    return np.asarray(smoothed_x, dtype=np.float32)


def mse(clean, test):
    return float(np.mean((np.asarray(clean) - np.asarray(test)) ** 2))


def psnr(clean, test):
    m = mse(clean, test)
    return float("inf") if m == 0 else float(-10.0 * np.log10(m))
