# Name : Ayushi Lodhi
# ERP-Id : RU-25-10364
# Unit : 04
# Question : 03




# Que : NumPy Numerical Weather/Sales Matrix Analyzer Array Creation, Indexing, Slicing, Reshaping & Broadcasting

import numpy as np


data = np.random.randint(10, 100, 120)


matrix = data.reshape(30, 4)

print("30 Days Data:")
print(matrix)


weekly = matrix.reshape(3, 10, 4)

print("\nWeekly Data:")
print(weekly)


print("\nRow-wise Sum:")
print(np.sum(matrix, axis=1))

print("\nRow-wise Mean:")
print(np.mean(matrix, axis=1))

print("\nRow-wise Standard Deviation:")
print(np.std(matrix, axis=1))


print("\nColumn-wise Sum:")
print(np.sum(matrix, axis=0))

print("\nColumn-wise Mean:")
print(np.mean(matrix, axis=0))

print("\nColumn-wise Standard Deviation:")
print(np.std(matrix, axis=0))

print("\nMaximum Value Index for Each City:")
print(np.argmax(matrix, axis=0))


print("\nFirst Week Data:")
print(weekly[0])

print("\nSecond Store Data:")
print(matrix[:, 1])


limit = np.percentile(matrix, 90)

outliers = matrix[matrix > limit]

print("\n90th Percentile:", limit)
print("Outliers:")
print(outliers)


column_sum = np.sum(matrix, axis=0)

percentage = (matrix / column_sum) * 100

print("\nPercentage Share:")
print(percentage)


tax_data = matrix * 1.05

print("\nData After 5% Tax:")
print(tax_data)


matrix = matrix.astype(float)

matrix[0, 0] = np.nan
matrix[1, 1] = np.nan

for i in range(4):
    median = np.nanmedian(matrix[:, i])
    matrix[np.isnan(matrix[:, i]), i] = median

print("\nData After Replacing Missing Values:")
print(matrix)
