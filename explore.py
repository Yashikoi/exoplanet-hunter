import matplotlib.pyplot as plt
import pandas as pd
# This code is for exploring the dataset. It reads the CSV file, prints the shape of the DataFrame, shows the first few rows, and counts the occurrences of each label in the 'LABEL' column.
# dataframe is a 2D data structure that can hold data of different types (like a table in a database or an Excel spreadsheet). It has labeled axes (rows and columns) and provides various functionalities for data manipulation and analysis.
df = pd.read_csv("exoTrain.csv")
print(df.shape)
# This line prints the first five rows of the DataFrame, allowing you to see a sample of the data and understand its structure.
print(df.head())
print(df['LABEL'].value_counts())

# 5087 rows = number of samples in the dataset
# 3196 columns = 1 column for the label (LABEL) and 3195 columns for the flux values over time (FLUX.1, FLUX.2, ..., FLUX.3195). Each row represents a star, and the 'LABEL' column indicates whether the star has a planet (2) or not (1). The remaining columns contain the flux measurements at different time points, which can be used to analyze the brightness of the star and identify potential transits caused by orbiting planets.
# plot a star WITH a planet (label = 2) #NASA labels stars with planets as 2, and stars without planets as 1. So we can filter the DataFrame to get the first row where the 'LABEL' column is equal to 2, which corresponds to a star with a planet. We then select all columns except the first one (which is the 'LABEL' column) to get the flux values over time for that star. Finally, we plot these values using Matplotlib.
# iloc is used to select the first row where the 'LABEL' column is equal to 2, and all columns except the first one (which is the 'LABEL' column) are selected to get the flux values over time for that star. The resulting Series object is stored in the variable 'planet_star'because it represents the flux values for a star that has a planet. We can then plot these values using Matplotlib to visualize the brightness of the star over time, which may show dips in brightness when the planet transits in front of the star.
# iloc = integer-location based indexing for selection by position. It allows us to select rows and columns by their integer positions in the DataFrame. In this case, we are selecting the first row (index 0) where the 'LABEL' column is equal to 2, and all columns except the first one (index 1 onwards) to get the flux values over time for that star with a planet.
# plot a star WITH a planet (label = 2) #NASA labels stars with planets as 2, and stars without planets as 1. So we can filter the DataFrame to get the first row where the 'LABEL' column is equal to 2, which corresponds to a star with a planet. We then select all columns except the first one (which is the 'LABEL' column) to get the flux values over time for that star. Finally, we plot these values using Matplotlib.
planet_star = df[df['LABEL'] == 2].iloc[0, 1:]
plt.figure(figsize=(12, 4))
plt.plot(planet_star.values)
plt.title("Star WITH a planet")
plt.xlabel("Time")
plt.ylabel("Flux (brightness)")
plt.show()

# plot a star WITHOUT a planet (label = 1) #NASA labels stars with planets as 2, and stars without planets as 1. So we can filter the DataFrame to get the first row where the 'LABEL' column is equal to 1, which corresponds to a star without a planet. We then select all columns except the first one (which is the 'LABEL' column) to get the flux values over time for that star. Finally, we plot these values using Matplotlib.
no_planet_star = df[df['LABEL'] == 1].iloc[0, 1:]
plt.figure(figsize=(12, 4))  # This line creates a new figure with a specified size of 12 inches in width and 4 inches in height. This is done to ensure that the plot has enough space to display the data clearly and is not too cramped. By setting the figure size, we can improve the readability of the plot and make it easier to analyze the flux values over time for the star without a planet.
plt.plot(no_planet_star.values)
plt.title("Star WITHOUT a planet")
plt.xlabel("Time")
plt.ylabel("Flux (brightness)")
plt.show()  # opens the graphical window to display the plot. It is necessary to call plt.show() after creating the plot to ensure that it is rendered and displayed on the screen. Without this command, the plot may not be visible, especially when running the code in certain environments (like scripts or Jupyter notebooks).
