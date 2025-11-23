import numpy as np
arr = np.array([3, 5, 7, 9, 11, 15])
print("Min:", arr.min())
print("Max:", arr.max())
print("Mean:", arr.mean())
print("Median:", np.median(arr))
print("Standard Deviation:", arr.std())
print("25th Percentile:", np.percentile(arr, 25)) 
print("Sorted Array:", np.sort(arr))


arr2 = np.array([1, 2, 3, 4, 5, 6])
print("Stack:", np.stack((arr, arr2), axis=0))
print("VStack:", np.vstack((arr, arr2)))
print("HStack:", np.hstack((arr, arr2)))