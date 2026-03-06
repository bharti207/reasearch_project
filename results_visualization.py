import matplotlib.pyplot as plt

methods = ["Row Deletion", "Mean", "Median", "Normalization"]
accuracy = [0.804, 0.747, 0.747, 0.747]

plt.bar(methods, accuracy)
plt.title("Effect of Data Cleaning Techniques on Model Accuracy")
plt.xlabel("Cleaning Method")
plt.ylabel("Accuracy")

plt.show()